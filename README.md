# Knotorious Web — React + FastAPI

A responsive camera-capture web prototype for your existing PyTorch ResNet-50 classifier.

## Features
- Responsive mobile-first interface with separate Capture and Results screens
- Phone camera capture using `getUserMedia` (HTTPS required on deployed sites; localhost is allowed for local development)
- Optional image upload fallback
- FastAPI backend loads the existing full PyTorch model
- Preserves preprocessing: `Resize(256)`, `CenterCrop(224)`, `ToTensor()`, ImageNet normalization
- Class mapping: `0 = Loose`, `1 = Tight`
- Converts model log probabilities with `exp()` and returns confidence scores
- Upload size limit and basic image validation

> Research prototype only. Not validated for clinical use. Model confidence is not a measure of clinical safety or certainty.

## Project layout
```
KnotoriousWeb/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   └── main.py
│   ├── requirements.txt
│   └── models/top_and_side_resnet_full.pth
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── main.jsx
│       ├── App.jsx
│       └── styles.css
├── .gitignore
└── start-local.sh
```

## 1. Add your model
Copy `top_and_side_resnet_full (1).pth` into:
`backend/models/top_and_side_resnet_full (1).pth`

The provided model is expected to be a full serialized torchvision ResNet model, as the original project inspection indicated. The backend loads it with `weights_only=False`. Only use a trusted model file because full-object PyTorch checkpoints can execute code when loaded.

If your model file has a different name, set `KNOTORIOUS_MODEL_PATH` to its path before starting the backend.

## 2. Requirements
- Python 3.10 or 3.11 recommended
- Node.js 20+ recommended
- For PyTorch, install the CPU build suitable for your OS from https://pytorch.org/get-started/locally/

### Backend
From the project root:

```bash
cd backend
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install PyTorch and torchvision separately if the requirements install does not provide a compatible build:
```bash
pip install torch torchvision
```

Start the API:
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
Check `http://127.0.0.1:8000/health` and API docs at `http://127.0.0.1:8000/docs`.

### Frontend
Open a second terminal from the project root:
```bash
cd frontend
npm install
npm run dev -- --host 0.0.0.0
```
Open the URL printed by Vite, usually `http://localhost:5173`.

The frontend calls `http://localhost:8000` by default. To change it, create `frontend/.env`:
```env
VITE_API_BASE_URL=http://localhost:8000
```

## 3. Test on a phone
- For a first pass, open the app on the same computer and test with an image upload.
- A phone cannot use the computer's `localhost` as the API host. For phone testing on the same Wi-Fi, set `VITE_API_BASE_URL` to your computer's LAN IP, for example `http://192.168.1.20:8000`, and start the API with `--host 0.0.0.0`.
- Camera access requires a secure context: HTTPS when deployed, or localhost on the same device. Mobile browsers generally will not permit camera access to a plain HTTP LAN address. For reliable phone camera testing, deploy frontend/API over HTTPS or use a secure tunnel.
- Avoid uploading identifiable patient information to a prototype server.

## 4. Deploying
Deploy the frontend to a static host (for example Vercel or Netlify) and the FastAPI backend to a Python host that supports PyTorch and persistent model files. Set `VITE_API_BASE_URL` to the deployed API URL and configure backend CORS to allow only the frontend origin before public use. The sample CORS policy is permissive for local development; restrict it for deployment.

## Troubleshooting
- **Model not found:** copy the `.pth` file to `backend/models/` or set `KNOTORIOUS_MODEL_PATH`.
- **Model load fails:** the backend assumes the `.pth` is a trusted, complete serialized model object. If it is a `state_dict`, the loader must be changed to instantiate the exact architecture first.
- **Wrong predictions:** verify the same image preprocessing and class mapping as training. This app uses shortest-side resize to 256 then center crop 224, matching the specified pipeline.
- **Camera doesn't start:** grant browser camera permission; use HTTPS or localhost; close other apps using the camera.
- **CORS errors:** set `CORS_ORIGINS` to the exact frontend origin, comma-separated.

## Security notes
This is a starter prototype. Before real deployment, restrict CORS, add authentication/rate limits, enforce upload limits, add operational monitoring, and establish privacy/retention policies. Do not use for clinical decisions until appropriately validated.
