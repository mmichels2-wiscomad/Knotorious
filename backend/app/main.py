from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import hf_hub_download
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

APP_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = APP_DIR.parent / "models" / "top_and_side_resnet_full (1).pth"
MODEL_PATH = Path(os.environ.get("KNOTORIOUS_MODEL_PATH", str(DEFAULT_MODEL)))
HF_REPO_ID = os.environ.get("HF_REPO_ID", "mmichels2/knotorious-model").strip()
HF_MODEL_FILENAME = os.environ.get("HF_MODEL_FILENAME", "top_and_side_resnet_full (1).pth")
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(12 * 1024 * 1024)))

origins = [origin.strip() for origin in os.environ.get("CORS_ORIGINS", "*").split(",") if origin.strip()]
app = FastAPI(title="Knotorious API", version="1.0.0",
              description="Research prototype for suture-knot image classification.")
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False,
                   allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["*"])

preprocess = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

model: Any = None
model_error: str | None = None


def load_model() -> None:
    """Load a local checkpoint first, otherwise download the configured HF file."""
    global model, model_error
    try:
        model_path = MODEL_PATH
        if not model_path.is_file():
            if not HF_REPO_ID:
                raise FileNotFoundError(f"Local model not found at {MODEL_PATH} and HF_REPO_ID is unset.")
            token = os.environ.get("HF_TOKEN") or None
            model_path = Path(hf_hub_download(repo_id=HF_REPO_ID, filename=HF_MODEL_FILENAME,
                                              repo_type="model", token=token))

        # This project checkpoint is a complete serialized nn.Module. Only load
        # a checkpoint from a repository you control and trust.
        loaded = torch.load(str(model_path), map_location="cpu", weights_only=False)
        if not isinstance(loaded, torch.nn.Module):
            raise TypeError("Checkpoint is not a complete torch.nn.Module. A state_dict requires the original model architecture.")
        loaded.eval()
        model = loaded
        model_error = None
        print(f"Knotorious model loaded from {model_path}")
    except Exception as exc:
        model = None
        model_error = f"{type(exc).__name__}: {exc}"
        print(f"Knotorious model failed to load: {model_error}")


@app.on_event("startup")
def startup_event() -> None:
    load_model()


@app.get("/")
def root():
    return {"name": "Knotorious API", "status": "ok", "model_loaded": model is not None, "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None, "model_error": model_error}


@app.get("/ready")
def ready():
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not ready.")
    return {"ready": True}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="The classification model is not ready. Check the API /health endpoint.")
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Please upload an image file.")

    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.close()
    if not raw:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Image is too large. Maximum size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")

    try:
        with Image.open(io.BytesIO(raw)) as source:
            image = source.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="Could not read this image. Try a JPEG, PNG, or WebP image.")

    tensor = preprocess(image).unsqueeze(0)
    try:
        with torch.inference_mode():
            output = model(tensor)
            if isinstance(output, (tuple, list)):
                output = output[0]
            if output.ndim != 2 or output.shape != (1, 2):
                raise ValueError(f"Expected model output shape [1, 2], got {tuple(output.shape)}")
            # Softmax is valid for both the trained LogSoftmax output and logits.
            probabilities = torch.softmax(output, dim=1)[0]
            class_id = int(torch.argmax(probabilities).item())
    except Exception as exc:
        print(f"Inference error: {type(exc).__name__}: {exc}")
        raise HTTPException(status_code=500, detail="The model could not analyze this image. Please try another image.")

    labels = {0: "Loose", 1: "Tight"}
    return {
        "label": labels[class_id], "class_id": class_id,
        "confidence": float(probabilities[class_id].item()),
        "probabilities": {"Loose": float(probabilities[0].item()), "Tight": float(probabilities[1].item())},
        "filename": file.filename or "uploaded-image",
        "note": "Experimental classification only; not a clinical safety determination.",
    }
