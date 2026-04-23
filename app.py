"""
app.py
------
Main Flask application for the Underwater Plastic & Marine Life Detection System.

Routes:
  GET  /           → Upload page
  POST /analyse    → Run analysis pipeline, return results page
  GET  /processed/<filename>  → Serve annotated images
  GET  /health     → Simple health-check endpoint (JSON)
"""

import os
import uuid
import logging
from pathlib import Path

from flask import (
    Flask, render_template, request,
    redirect, url_for, jsonify, send_from_directory,
)
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

from utils.ai_analyzer    import run_full_analysis
from utils.image_processor import process_image

# ── Bootstrap ─────────────────────────────────────────────────────────────────

load_dotenv()   # reads .env file into os.environ

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ── App Factory ───────────────────────────────────────────────────────────────

app = Flask(__name__)

app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-change-me")

# Maximum upload size (default 16 MB)
_max_mb = int(os.environ.get("MAX_CONTENT_LENGTH_MB", 16))
app.config["MAX_CONTENT_LENGTH"] = _max_mb * 1024 * 1024

# ── Directory Configuration ───────────────────────────────────────────────────

BASE_DIR       = Path(__file__).parent
UPLOAD_DIR     = BASE_DIR / "static" / "uploads"
PROCESSED_DIR  = BASE_DIR / "static" / "processed"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}


# ── Helpers ───────────────────────────────────────────────────────────────────

def allowed_file(filename: str) -> bool:
    """Return True if the file has an allowed image extension."""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def unique_filename(original: str) -> str:
    """Prepend a UUID to avoid filename collisions on disk."""
    safe  = secure_filename(original)
    stem  = Path(safe).stem
    ext   = Path(safe).suffix
    return f"{uuid.uuid4().hex[:8]}_{stem}{ext}"


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Landing page with upload form."""
    return render_template("index.html")


@app.route("/analyse", methods=["POST"])
def analyse():
    """
    Handles image upload and runs the full AI analysis pipeline.
    On success: renders results.html with all findings.
    On error:   re-renders index.html with an error message.
    """
    # ── 1. Validate uploaded file ─────────────────────────────────────────
    if "image" not in request.files:
        return render_template("index.html", error="No file part in the request.")

    file = request.files["image"]

    if file.filename == "":
        return render_template("index.html", error="No file selected.")

    if not allowed_file(file.filename):
        return render_template(
            "index.html",
            error=f"Unsupported file type. Please upload: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    # ── 2. Save original upload ───────────────────────────────────────────
    filename      = unique_filename(file.filename)
    upload_path   = str(UPLOAD_DIR / filename)
    file.save(upload_path)
    logger.info("Saved upload → %s", upload_path)

    # ── 3. Run AI pipeline ────────────────────────────────────────────────
    try:
        analysis = run_full_analysis(upload_path)
    except ValueError as exc:
        # Likely missing API key
        logger.error("Config error: %s", exc)
        return render_template("index.html", error=f"Configuration error: {exc}")
    except Exception as exc:
        logger.exception("Analysis pipeline failed")
        return render_template("index.html", error=f"Analysis failed: {exc}")

    # ── 4. Draw bounding boxes & save processed image ─────────────────────
    try:
        img_result = process_image(
            image_path  = upload_path,
            detections  = analysis["detections"],
            output_dir  = str(PROCESSED_DIR),
        )
    except Exception as exc:
        logger.exception("Image processing failed")
        img_result = {"filename": None, "base64_preview": None}

    # ── 5. Build summary stats ────────────────────────────────────────────
    stats = {
        "total_detections": len(analysis["detections"]),
        "marine_count":     len(analysis["marine_animals"]),
        "plastic_count":    len(analysis["plastics"]),
        "recyclable_count": sum(
            1 for p in analysis["plastics"] if p.get("recyclable")
        ),
        "high_risk_count":  sum(
            1 for a in analysis["marine_animals"] if a.get("risk_level") == "High"
        ),
    }

    return render_template(
        "results.html",
        # Image paths
        original_filename = filename,
        processed_filename = img_result["filename"],
        processed_b64      = img_result["base64_preview"],
        # Analysis results
        marine_animals = analysis["marine_animals"],
        plastics       = analysis["plastics"],
        summary        = analysis["summary"],
        stats          = stats,
    )


@app.route("/processed/<path:filename>")
def processed_image(filename):
    """Serve annotated result images."""
    return send_from_directory(str(PROCESSED_DIR), filename)


@app.route("/health")
def health():
    """Simple health-check used by container orchestrators."""
    return jsonify({"status": "ok", "service": "underwater-detection"})


# ── Error Handlers ────────────────────────────────────────────────────────────

@app.errorhandler(413)
def too_large(e):
    return render_template(
        "index.html",
        error=f"File too large. Maximum size is {_max_mb} MB.",
    ), 413


@app.errorhandler(404)
def not_found(e):
    return render_template("index.html", error="Page not found."), 404


@app.errorhandler(500)
def server_error(e):
    return render_template("index.html", error="Internal server error."), 500


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port  = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_ENV", "production") == "development"
    logger.info("Starting on http://127.0.0.1:%d  (debug=%s)", port, debug)
    app.run(host="0.0.0.0", port=port, debug=debug)
