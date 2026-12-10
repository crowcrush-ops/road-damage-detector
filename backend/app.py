import io
import mimetypes
import os
import sqlite3
import tempfile
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2
from dotenv import load_dotenv
from flask import Flask, abort, jsonify, request, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename

from services.detector import ModelNotConfigured, RoadDamageDetector
from services.report import build_pdf
from services.supabase_store import SupabaseStore

load_dotenv()
BASE_DIR = Path(__file__).resolve().parent
ALLOWED = {"jpg", "jpeg", "png", "webp"}
ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}

def configured_path(value, fallback):
    path = Path(value or fallback)
    return path if path.is_absolute() else BASE_DIR / path

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.getenv("SECRET_KEY", "development-only-secret"),
    MAX_CONTENT_LENGTH=int(os.getenv("MAX_CONTENT_LENGTH", 10 * 1024 * 1024)),
    DATABASE=configured_path(os.getenv("DATABASE_PATH"), "instance/roadguard.db"),
    UPLOAD_DIR=configured_path(os.getenv("UPLOAD_DIR"), "storage/uploads"),
    ANNOTATED_DIR=configured_path(os.getenv("ANNOTATED_DIR"), "storage/annotated"),
)
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
SUPABASE_STORAGE_BUCKET = os.getenv("SUPABASE_STORAGE_BUCKET", "roadguard-images")
if bool(SUPABASE_URL) != bool(SUPABASE_SERVICE_ROLE_KEY):
    raise RuntimeError("Set both SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY to enable Supabase.")

supabase_store = None
if SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY:
    from supabase import create_client

    supabase_store = SupabaseStore(
        create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY),
        SUPABASE_STORAGE_BUCKET,
    )

# Development defaults cover the local Vite host names and ports. In deployment,
# set CORS_ORIGINS to the exact HTTPS frontend origin(s).
CORS(app, resources={r"/api/*": {"origins": os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://127.0.0.1:5174,http://127.0.0.1:5175").split(",")}})

for directory in (app.config["DATABASE"].parent, app.config["UPLOAD_DIR"], app.config["ANNOTATED_DIR"]):
    directory.mkdir(parents=True, exist_ok=True)

detector = RoadDamageDetector(
    configured_path(os.getenv("MODEL_WEIGHTS_PATH"), "models/road_damage.onnx"),
    float(os.getenv("CONFIDENCE_THRESHOLD", "0.01")),
)

@contextmanager
def db():
    connection = sqlite3.connect(app.config["DATABASE"])
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with connection:
            yield connection
    finally:
        connection.close()

def init_db():
    with db() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS analyses (
          id TEXT PRIMARY KEY, original_filename TEXT NOT NULL, stored_filename TEXT NOT NULL,
          annotated_filename TEXT, created_at TEXT NOT NULL, total_detections INTEGER NOT NULL DEFAULT 0,
          latitude REAL, longitude REAL, location_name TEXT
        );
        CREATE TABLE IF NOT EXISTS detections (
          id INTEGER PRIMARY KEY AUTOINCREMENT, analysis_id TEXT NOT NULL,
          category TEXT NOT NULL, confidence REAL NOT NULL, x1 INTEGER NOT NULL, y1 INTEGER NOT NULL,
          x2 INTEGER NOT NULL, y2 INTEGER NOT NULL,
          FOREIGN KEY(analysis_id) REFERENCES analyses(id) ON DELETE CASCADE
        );
        """)
        columns = {row[1] for row in con.execute("PRAGMA table_info(analyses)").fetchall()}
        if "latitude" not in columns:
            con.execute("ALTER TABLE analyses ADD COLUMN latitude REAL")
        if "longitude" not in columns:
            con.execute("ALTER TABLE analyses ADD COLUMN longitude REAL")
        if "location_name" not in columns:
            con.execute("ALTER TABLE analyses ADD COLUMN location_name TEXT")

def fetch_analysis(analysis_id):
    if supabase_store:
        return supabase_store.get_analysis(analysis_id)
    with db() as con:
        return con.execute("SELECT * FROM analyses WHERE id=?", (analysis_id,)).fetchone()

def list_analyses():
    if supabase_store:
        return supabase_store.list_analyses()
    with db() as con:
        return con.execute("SELECT * FROM analyses ORDER BY created_at DESC").fetchall()

def insert_analysis(analysis):
    if supabase_store:
        supabase_store.insert_analysis({
            "id": analysis["id"],
            "original_filename": analysis["original_filename"],
            "stored_filename": analysis["stored_filename"],
            "created_at": analysis["created_at"],
        })
        return
    with db() as con:
        con.execute(
            "INSERT INTO analyses(id,original_filename,stored_filename,created_at,latitude,longitude,location_name) VALUES (?,?,?,?,?,?,?)",
            (analysis["id"], analysis["original_filename"], analysis["stored_filename"], analysis["created_at"], analysis.get("latitude"), analysis.get("longitude"), analysis.get("location_name")),
        )

def update_detection_result(analysis_id, annotated_filename, detections):
    total = len(detections)
    if supabase_store:
        supabase_store.update_analysis(
            analysis_id,
            {
                "annotated_filename": annotated_filename,
                "total_detections": total,
                "detections": detections,
            },
        )
        return
    with db() as con:
        con.execute("DELETE FROM detections WHERE analysis_id=?", (analysis_id,))
        con.executemany(
            "INSERT INTO detections(analysis_id,category,confidence,x1,y1,x2,y2) VALUES (?,?,?,?,?,?,?)",
            [
                (analysis_id, d["category"], d["confidence"], d["x1"], d["y1"], d["x2"], d["y2"])
                for d in detections
            ],
        )
        con.execute(
            "UPDATE analyses SET annotated_filename=?, total_detections=? WHERE id=?",
            (annotated_filename, total, analysis_id),
        )

def remove_analysis_record(analysis_id):
    if supabase_store:
        supabase_store.delete_analysis(analysis_id)
        return
    with db() as con:
        con.execute("DELETE FROM analyses WHERE id=?", (analysis_id,))

def save_image_file(filename, folder, content, content_type):
    if supabase_store:
        storage_path = f"{folder}/{filename}"
        supabase_store.upload_file(
            storage_path,
            content,
            content_type,
            upsert=folder == "annotated",
        )
        return storage_path
    (app.config["UPLOAD_DIR"] if folder == "originals" else app.config["ANNOTATED_DIR"]).joinpath(filename).write_bytes(content)
    return filename

def read_image_file(filename, folder):
    if supabase_store:
        return supabase_store.download_file(filename)
    directory = app.config["UPLOAD_DIR"] if folder == "originals" else app.config["ANNOTATED_DIR"]
    return (directory / filename).read_bytes()

def extension(filename):
    return filename.rsplit(".", 1)[1].lower() if "." in filename else ""

def error(message, status=400): return jsonify({"error": message}), status

def image_url(analysis_id, kind): return f"/api/history/{analysis_id}/image/{kind}"

def serialise_analysis(row, include_detections=False):
    payload = dict(row)
    payload.pop("stored_filename", None)
    payload["original_image_url"] = image_url(row["id"], "original")
    payload["annotated_image_url"] = image_url(row["id"], "annotated") if row["annotated_filename"] else None
    if include_detections:
        if supabase_store:
            payload["detections"] = payload.get("detections") or []
        else:
            with db() as con:
                payload["detections"] = [dict(d) for d in con.execute("SELECT category, confidence, x1, y1, x2, y2 FROM detections WHERE analysis_id=?", (row["id"],))]
    else:
        payload.pop("detections", None)
    return payload

@app.post("/api/upload")
def upload():
    file = request.files.get("image")
    if not file or not file.filename: return error("An image file is required.")
    ext = extension(file.filename)
    if ext not in ALLOWED or file.mimetype not in ALLOWED_MIMES: return error("Unsupported image format. Use JPG, JPEG, PNG, or WEBP.")
    raw = file.read()
    if not raw: return error("The uploaded file is empty.")
    image = cv2.imdecode(__import__("numpy").frombuffer(raw, __import__("numpy").uint8), cv2.IMREAD_COLOR)
    if image is None: return error("The uploaded file is not a valid image.")
    latitude = request.form.get("latitude", "").strip()
    longitude = request.form.get("longitude", "").strip()
    location_name = request.form.get("location_name", "").strip() or None
    try:
        latitude = float(latitude) if latitude else None
        longitude = float(longitude) if longitude else None
    except ValueError:
        return error("Latitude and longitude must be valid numbers.")
    if latitude is not None and not -90 <= latitude <= 90:
        return error("Latitude must be between -90 and 90.")
    if longitude is not None and not -180 <= longitude <= 180:
        return error("Longitude must be between -180 and 180.")
    if (latitude is None) != (longitude is None):
        return error("Provide both latitude and longitude.")
    analysis_id = str(uuid.uuid4())
    stored = save_image_file(f"{analysis_id}.{ext}", "originals", raw, file.mimetype)
    original = secure_filename(file.filename) or f"road-image.{ext}"
    insert_analysis({
        "id": analysis_id,
        "original_filename": original,
        "stored_filename": stored,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "latitude": latitude,
        "longitude": longitude,
        "location_name": location_name,
    })
    return jsonify({"id": analysis_id, "original_filename": original, "original_image_url": image_url(analysis_id, "original")}), 201

@app.post("/api/detect")
def detect():
    body = request.get_json(silent=True) or {}
    analysis_id = body.get("analysis_id")
    if not analysis_id: return error("analysis_id is required.")
    analysis = fetch_analysis(analysis_id)
    if not analysis: return error("Analysis not found.", 404)
    threshold = body.get("confidence_threshold")
    try:
        threshold = float(threshold) if threshold is not None else detector.threshold
    except (TypeError, ValueError):
        return error("confidence_threshold must be between 0 and 1.")
    if not 0 <= threshold <= 1:
        return error("confidence_threshold must be between 0 and 1.")
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = Path(temp_dir) / Path(analysis["stored_filename"]).name
            source_path.write_bytes(read_image_file(analysis["stored_filename"], "originals"))
            results = detector.detect(source_path, threshold)
            annotated_path = Path(temp_dir) / f"{analysis_id}.jpg"
            detector.annotate(source_path, results, annotated_path)
            annotated_name = save_image_file(
                f"{analysis_id}.jpg",
                "annotated",
                annotated_path.read_bytes(),
                "image/jpeg",
            )
    except ModelNotConfigured as exc:
        return error(str(exc), 503)
    update_detection_result(analysis_id, annotated_name, results)
    row = fetch_analysis(analysis_id)
    return jsonify(serialise_analysis(row, True))

@app.get("/api/history")
def history():
    rows = list_analyses()
    return jsonify([serialise_analysis(row, True) for row in rows])

@app.get("/api/history/<analysis_id>")
def get_analysis(analysis_id):
    row = fetch_analysis(analysis_id)
    if not row: return error("Analysis not found.", 404)
    return jsonify(serialise_analysis(row, True))

@app.delete("/api/history/<analysis_id>")
def delete_analysis(analysis_id):
    row = fetch_analysis(analysis_id)
    if not row: return error("Analysis not found.", 404)
    remove_analysis_record(analysis_id)
    if supabase_store:
        supabase_store.remove_files([name for name in (row["stored_filename"], row["annotated_filename"]) if name])
    else:
        for folder, name in ((app.config["UPLOAD_DIR"], row["stored_filename"]), (app.config["ANNOTATED_DIR"], row["annotated_filename"])):
            if name: (folder / name).unlink(missing_ok=True)
    return "", 204

@app.get("/api/history/<analysis_id>/image/<kind>")
def get_image(analysis_id, kind):
    if kind not in {"original", "annotated"}: abort(404)
    row = fetch_analysis(analysis_id)
    if not row: abort(404)
    name = row["stored_filename"] if kind == "original" else row["annotated_filename"]
    if not name: abort(404)
    try:
        content = read_image_file(name, "originals" if kind == "original" else "annotated")
    except FileNotFoundError:
        abort(404)
    return send_file(
        io.BytesIO(content),
        mimetype=mimetypes.guess_type(Path(name).name)[0] or "application/octet-stream",
        download_name=Path(name).name,
    )

@app.get("/api/reports/<analysis_id>")
def report(analysis_id):
    row = fetch_analysis(analysis_id)
    if not row: return error("Analysis not found.", 404)
    annotated_path = app.config["ANNOTATED_DIR"] / row["annotated_filename"] if row["annotated_filename"] and not supabase_store else None
    if supabase_store and row["annotated_filename"]:
        with tempfile.TemporaryDirectory() as temp_dir:
            annotated_path = Path(temp_dir) / Path(row["annotated_filename"]).name
            annotated_path.write_bytes(read_image_file(row["annotated_filename"], "annotated"))
            pdf = build_pdf(row, serialise_analysis(row, True)["detections"], annotated_path)
    else:
        pdf = build_pdf(row, serialise_analysis(row, True)["detections"], annotated_path)
    return send_file(pdf, mimetype="application/pdf", as_attachment=True, download_name=f"roadguard-report-{analysis_id[:8]}.pdf")

@app.get("/api/health")
def health(): return jsonify({"status": "ok", "model": detector.status()})

@app.errorhandler(413)
def too_large(_): return error("Image exceeds the maximum upload size.", 413)

if supabase_store is None:
    init_db()
if __name__ == "__main__": app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=os.getenv("FLASK_ENV") == "development")
