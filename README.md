# RoadGuard AI

RoadGuard AI is an image-based road-condition inspection application. It uses a Flask REST API, SQLite, OpenCV and a compatible road-damage-trained YOLO model; the React/Vite dashboard provides upload, annotations, history and PDF reports.

## Important model setup

This project intentionally does **not** use generic YOLO weights: they do not understand road-damage categories. Runtime inference uses the included `backend/models/road_damage.onnx` model with ONNX Runtime, avoiding PyTorch's larger inference memory footprint. It detects the trained `D00`, `D10`, `D20`, and `D40` classes at the original 384-pixel input size; if you replace the model, provide an ONNX file with the same class-name metadata and set `MODEL_WEIGHTS_PATH`. A legacy `.pt` path is resolved to the sibling `.onnx` file for compatibility. New analyses default to a 1% confidence threshold so weaker damage candidates such as potholes are surfaced; review low-confidence detections manually because this can increase false positives. The API health endpoint reports whether the ONNX model loaded successfully. No detection is fabricated.

## Run locally

1. Backend: `cd backend`, create/activate a Python 3.11 virtual environment, run `pip install -r requirements.txt`, copy `.env.example` to `.env`, then run `python app.py`.
2. Frontend: `cd frontend`, run `npm install`, copy `.env.example` to `.env`, then run `npm run dev`.
3. Open the Vite URL (normally `http://localhost:5173`). API health is at `http://localhost:5000/api/health`.

The server creates the SQLite database and image storage directories automatically. Uploads accept JPG, JPEG, PNG, and WEBP up to 10 MB.

## Persistent storage on Render Free

Render Free does not provide persistent local disks. To keep upload history and images across restarts, configure a Supabase project:

1. In Supabase, run `backend/supabase_schema.sql` in the SQL Editor.
2. Create a **private** Storage bucket named `roadguard-images`.
3. In the Render API service environment, set `SUPABASE_URL` to the Supabase project URL and `SUPABASE_SERVICE_ROLE_KEY` to the server-side service-role key. Keep this key out of frontend variables and source control. `SUPABASE_STORAGE_BUCKET` defaults to `roadguard-images`.
4. Redeploy the API. New uploads will store metadata in Supabase Postgres and image files in the private bucket. The API continues serving images through its existing image routes.

The Supabase values must both be set; if both are blank, local development uses SQLite and local folders. Existing local or Render uploads are not copied automatically. The free Supabase tier has usage limits, so monitor its storage and database quotas.
All uploads sent to the same API are stored together; this app does not currently have login accounts or record the uploader's identity.

## API

`POST /api/upload` (multipart field `image`) creates an analysis; `POST /api/detect` with `{ "analysis_id": "...", "confidence_threshold": 0.4 }` performs inference. Also available: `GET /api/history`, `GET /api/history/:id`, `DELETE /api/history/:id`, `GET /api/reports/:id`, and `GET /api/health`.

## Deployment

Build the frontend with `npm run build` and deploy `frontend/dist` to Cloudflare Pages. Set `VITE_API_BASE_URL` to the HTTPS URL of the backend when building. Deploy `backend` to a Python service that runs `gunicorn app:app` (the included `Procfile` supports common platforms) and set environment variables from `.env.example`, especially `CORS_ORIGINS` and `MODEL_WEIGHTS_PATH`.

Render Free has 512 MB RAM and 0.1 CPU, and its filesystem is ephemeral. ONNX Runtime lowers inference memory use compared with loading PyTorch, but Free-tier cold starts and CPU limits can still affect response time. Uploaded images, annotations, and SQLite history may be lost on restart; use persistent storage for data that must survive restarts.
