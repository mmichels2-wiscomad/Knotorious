from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import hf_hub_download
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

APP_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = APP_DIR.parent / "models" / "top_and_side_resnet_full (1).pth"
MODEL_PATH = Path(
    os.environ.get("KNOTORIOUS_MODEL_PATH", str(DEFAULT_MODEL))
)

HF_REPO_ID = os.environ.get("HF_REPO_ID", "")
HF_MODEL_FILENAME = os.environ.get(
    "HF_MODEL_FILENAME",
    "top_and_side_resnet_full (1).pth"
)
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(12 * 1024 * 1024)))

# Local-development default. For deployment, set CORS_ORIGINS to your frontend origin(s).
cors_value = os.environ.get("CORS_ORIGINS", "*")
allowed_origins = [origin.strip() for origin in cors_value.split(",") if origin.strip()]
app = FastAPI(title="Knotorious API", version="0.1.0",
              description="Experimental suture-knot image classification API.")
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

model: Any = None
model_error: str | None = None



def load_model() -> None:
    global model, model_error

    try:
        model_path = MODEL_PATH

        # On Render, download the model from the private Hugging Face repo.
        hf_token = os.environ.get("HF_TOKEN")

        if HF_REPO_ID and hf_token:
            model_path = Path(
                hf_hub_download(
                    repo_id=HF_REPO_ID,
                    filename=HF_MODEL_FILENAME,
                    repo_type="model",
                    token=hf_token,
                )
            )

        if not model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        # Only load a model file you trust.
        loaded = torch.load(
            str(model_path),
            map_location="cpu",
            weights_only=False,
        )

        if not isinstance(loaded, torch.nn.Module):
            raise TypeError(
                "The .pth file did not contain a complete torch.nn.Module. "
                "If it is a state_dict, the exact training architecture is needed."
            )

        loaded.eval()
        model = loaded
        model_error = None

    except Exception as exc:
        model = None
        # Do not include secrets such as the Hugging Face token in error messages.
        model_error = f"{type(exc).__name__}: {exc}"



@app.on_event("startup")
def startup_event() -> None:
    load_model()


@app.get("/")
def root():
    return {"name": "Knotorious API", "status": "ok", "model_loaded": model is not None}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_path": str(MODEL_PATH),
        "model_error": model_error,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail=model_error or "Model is not loaded.")
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Please upload an image file.")

    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if not raw:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is too large. Maximum size is 12 MB.")

    try:
        with Image.open(io.BytesIO(raw)) as im:
            image = im.convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Could not read this image. Try a JPEG or PNG.")

    tensor = preprocess(image).unsqueeze(0)
    try:
        with torch.inference_mode():
            output = model(tensor)
            if isinstance(output, (tuple, list)):
                output = output[0]
            if output.ndim != 2 or output.shape[0] != 1 or output.shape[1] != 2:
                raise ValueError(f"Expected model output shape [1, 2], got {tuple(output.shape)}")
            # This model returns LogSoftmax output, so exp() gives class probabilities.
            probs = torch.exp(output)[0]
            probs = probs / probs.sum().clamp_min(1e-12)
            class_id = int(torch.argmax(probs).item())
            confidence = float(probs[class_id].item())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {type(exc).__name__}: {exc}")

    labels = {0: "Loose", 1: "Tight"}
    return {
        "label": labels[class_id],
        "class_id": class_id,
        "confidence": confidence,
        "probabilities": {
            "Loose": float(probs[0].item()),
            "Tight": float(probs[1].item()),
        },
        "filename": file.filename or "captured-image",
        "note": "Experimental classification only; not a clinical safety determination.",
    }
