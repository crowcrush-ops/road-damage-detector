import os
import sqlite3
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
          annotated_filename TEXT, created_at TEXT NOT NULL, total_detections INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS detections (
          id INTEGER PRIMARY KEY AUTOINCREMENT, analysis_id TEXT NOT NULL,
          category TEXT NOT NULL, confidence REAL NOT NULL, x1 INTEGER NOT NULL, y1 INTEGER NOT NULL,
          x2 INTEGER NOT NULL, y2 INTEGER NOT NULL,
          FOREIGN KEY(analysis_id) REFERENCES analyses(id) ON DELETE CASCADE
        );
        """)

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
        with db() as con:
            payload["detections"] = [dict(d) for d in con.execute("SELECT category, confidence, x1, y1, x2, y2 FROM detections WHERE analysis_id=?", (row["id"],))]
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
    analysis_id = str(uuid.uuid4())
    stored = f"{analysis_id}.{ext}"
    (app.config["UPLOAD_DIR"] / stored).write_bytes(raw)
    original = secure_filename(file.filename) or f"road-image.{ext}"
    with db() as con:
        con.execute("INSERT INTO analyses(id,original_filename,stored_filename,created_at) VALUES (?,?,?,?)", (analysis_id, original, stored, datetime.now(timezone.utc).isoformat()))
    return jsonify({"id": analysis_id, "original_filename": original, "original_image_url": image_url(analysis_id, "original")}), 201

@app.post("/api/detect")
def detect():
    body = request.get_json(silent=True) or {}
    analysis_id = body.get("analysis_id")
    if not analysis_id: return error("analysis_id is required.")
    with db() as con:
        analysis = con.execute("SELECT * FROM analyses WHERE id=?", (analysis_id,)).fetchone()
    if not analysis: return error("Analysis not found.", 404)
    threshold = body.get("confidence_threshold")
    try:
        threshold = float(threshold) if threshold is not None else detector.threshold
    except (TypeError, ValueError):
        return error("confidence_threshold must be between 0 and 1.")
    if not 0 <= threshold <= 1:
        return error("confidence_threshold must be between 0 and 1.")
    try:
        results = detector.detect(app.config["UPLOAD_DIR"] / analysis["stored_filename"], threshold)
    except ModelNotConfigured as exc:
        return error(str(exc), 503)
    annotated_name = f"{analysis_id}.jpg"
    detector.annotate(app.config["UPLOAD_DIR"] / analysis["stored_filename"], results, app.config["ANNOTATED_DIR"] / annotated_name)
    with db() as con:
        con.execute("DELETE FROM detections WHERE analysis_id=?", (analysis_id,))
        con.executemany("INSERT INTO detections(analysis_id,category,confidence,x1,y1,x2,y2) VALUES (?,?,?,?,?,?,?)", [(analysis_id, d["category"],d["confidence"],d["x1"],d["y1"],d["x2"],d["y2"]) for d in results])
        con.execute("UPDATE analyses SET annotated_filename=?, total_detections=? WHERE id=?", (annotated_name, len(results), analysis_id))
        row = con.execute("SELECT * FROM analyses WHERE id=?", (analysis_id,)).fetchone()
    return jsonify(serialise_analysis(row, True))

@app.get("/api/history")
def history():
    with db() as con: rows = con.execute("SELECT * FROM analyses ORDER BY created_at DESC").fetchall()
    return jsonify([serialise_analysis(row, True) for row in rows])

@app.get("/api/history/<analysis_id>")
def get_analysis(analysis_id):
    with db() as con: row = con.execute("SELECT * FROM analyses WHERE id=?", (analysis_id,)).fetchone()
    if not row: return error("Analysis not found.", 404)
    return jsonify(serialise_analysis(row, True))

@app.delete("/api/history/<analysis_id>")
def delete_analysis(analysis_id):
    with db() as con:
        row = con.execute("SELECT * FROM analyses WHERE id=?", (analysis_id,)).fetchone()
        if not row: return error("Analysis not found.", 404)
        con.execute("DELETE FROM analyses WHERE id=?", (analysis_id,))
    for folder, name in ((app.config["UPLOAD_DIR"], row["stored_filename"]), (app.config["ANNOTATED_DIR"], row["annotated_filename"])):
        if name: (folder / name).unlink(missing_ok=True)
    return "", 204

@app.get("/api/history/<analysis_id>/image/<kind>")
def get_image(analysis_id, kind):
    if kind not in {"original", "annotated"}: abort(404)
    with db() as con: row = con.execute("SELECT * FROM analyses WHERE id=?", (analysis_id,)).fetchone()
    if not row: abort(404)
    name = row["stored_filename"] if kind == "original" else row["annotated_filename"]
    folder = app.config["UPLOAD_DIR"] if kind == "original" else app.config["ANNOTATED_DIR"]
    if not name or not (folder / name).is_file(): abort(404)
    return send_file(folder / name)

@app.get("/api/reports/<analysis_id>")
def report(analysis_id):
    with db() as con: row = con.execute("SELECT * FROM analyses WHERE id=?", (analysis_id,)).fetchone()
    if not row: return error("Analysis not found.", 404)
    pdf = build_pdf(row, serialise_analysis(row, True)["detections"], app.config["ANNOTATED_DIR"] / row["annotated_filename"] if row["annotated_filename"] else None)
    return send_file(pdf, mimetype="application/pdf", as_attachment=True, download_name=f"roadguard-report-{analysis_id[:8]}.pdf")

@app.get("/api/health")
def health(): return jsonify({"status": "ok", "model": detector.status()})

@app.errorhandler(413)
def too_large(_): return error("Image exceeds the maximum upload size.", 413)

init_db()
if __name__ == "__main__": app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=os.getenv("FLASK_ENV") == "development")
