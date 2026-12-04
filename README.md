# Knotorious

Knotorious is a responsive web interface for the team's experimental suture-knot image classifier. Users can capture a photo with a phone/computer camera or upload an image, review it, and receive the model's **Loose** or **Tight** classification with class probabilities.

> **Research prototype only.** This software is not validated for clinical use and must not be used to make patient-care, knot-safety, or treatment decisions. Model confidence is not a measure of clinical safety.

## Live architecture

- **Frontend:** React 18 + Vite, deployed as a Render static site.
- **API:** FastAPI + PyTorch, deployed as a Render Python web service.
- **Model hosting:** Hugging Face model repository mmichels2/knotorious-model; the API downloads the checkpoint at startup if it is not present locally.
- **Inference:** ResNet-50, Resize(256) → CenterCrop(224) → ImageNet normalization; class 0 = Loose, class 1 = Tight.

## Repository layout

- backend/app/main.py
- backend/requirements.txt
- frontend/index.html and frontend/src/
- render.yaml

## Deploy on Render

The root render.yaml defines both services. In the Render dashboard:

1. Choose **New → Blueprint** and connect this GitHub repository.
2. Render reads render.yaml and creates knotorious-api and knotorious-web.
3. Wait for the API build and first model download to finish. The checkpoint is about 90 MB, so first startup may take a few minutes.
4. Open https://knotorious-api.onrender.com/health and confirm model_loaded is true.
5. Open https://knotorious-web.onrender.com.

If you rename either Render service or use a custom domain, update VITE_API_BASE_URL and the API's CORS_ORIGINS environment variable to match the actual service URLs, then redeploy both services.

### Model hosting configuration

The API defaults to the public Hugging Face repository and filename configured in render.yaml. If the repository is private, add HF_TOKEN as a secret environment variable in Render. If the checkpoint filename changes, update HF_MODEL_FILENAME. Do not commit access tokens or model secrets to GitHub.

For local development, the API first checks backend/models/top_and_side_resnet_full (1).pth; if it is absent, it downloads the configured Hugging Face file. You can override the location with KNOTORIOUS_MODEL_PATH.

## Run locally (Windows PowerShell)

### 1. Backend

From the repository root:

```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Check http://127.0.0.1:8000/health and API documentation at http://127.0.0.1:8000/docs.

### 2. Frontend

Open a second PowerShell terminal from the repository root:

```powershell
cd frontend
npm ci
npm run dev
```

Open the local URL printed by Vite (normally http://localhost:5173). The frontend defaults to http://localhost:8000; set VITE_API_BASE_URL in frontend/.env.local to override it.

### 3. Camera testing

Camera access requires HTTPS on deployed sites. Browsers allow camera access on localhost during local development. A phone cannot use its own localhost to reach a computer-hosted API; use the deployed HTTPS site for phone testing.

## API

| Method | Route | Purpose |
|---|---|---|
| GET | / | API identity and model status |
| GET | /health | Health and model-load status |
| GET | /ready | Returns 200 only when the model is loaded |
| POST | /predict | Multipart image upload and classification |

The API accepts image uploads up to 12 MB and returns the predicted label, class ID, confidence, and probabilities for both classes.

## Current scope and next steps

The current website supports camera capture, image upload, image review, model inference, and a result screen. It does **not** yet include user accounts, persistent image/history storage, or per-user analytics. Those features require a database/authentication configuration (for example Supabase) and explicit decisions about image retention and privacy. They should be added before collecting any identifiable or patient-related images.

Before any broader release, add authentication and rate limiting, restrict CORS to the production frontend domain, define image-retention/privacy policies, add monitoring, and validate the model prospectively. Do not upload identifiable patient data to this prototype.
