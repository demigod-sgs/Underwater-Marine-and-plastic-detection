"""
utils/image_processor.py
------------------------
Handles all image manipulation:
  - Drawing bounding boxes + labels onto the image
  - Colour-coding by category (marine animal vs plastic)
  - Saving the annotated result to disk
  - Generating a base64 preview for inline HTML display

Uses PIL (Pillow) for drawing — no native display required (headless-safe).
OpenCV is imported only for optional future extensions.
"""

import os
import base64
import logging
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

# ── Colour Palette ────────────────────────────────────────────────────────────
# Each category gets a distinct RGBA colour for the bounding box + label bg.

CATEGORY_COLOURS = {
    "marine_animal":    (0,   220, 180, 255),   # vivid teal
    "plastic_waste":    (255,  80,  80, 255),   # coral red
    "recyclable":       (80,  200,  80, 255),   # green  (overlay for recyclable)
    "non_recyclable":   (255, 150,  50, 255),   # amber  (overlay for non-recyclable)
    "other":            (180, 180, 255, 255),   # soft purple
}

BOX_LINE_WIDTH = 3   # px
LABEL_PADDING  = 6   # px


# ── Font Helper ───────────────────────────────────────────────────────────────

def _get_font(size: int = 14) -> ImageFont.ImageFont:
    """
    Try to load a TrueType font; fall back to the built-in bitmap font
    so the code always works even in minimal Docker / CI environments.
    """
    font_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",         # macOS
        "C:/Windows/Fonts/arialbd.ttf",                # Windows
    ]
    for path in font_candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


# ── Core Drawing Function ─────────────────────────────────────────────────────

def draw_bounding_boxes(image_path: str, detections: list[dict]) -> Image.Image:
    """
    Draw labelled bounding boxes on a PIL Image.

    detections: list of dicts with at minimum:
        label      – display string
        category   – "marine_animal" | "plastic_waste" | "other"
        bbox       – [x_min, y_min, x_max, y_max]  (normalised 0–1)
        confidence – float 0–1

    Returns the annotated PIL Image (RGB).
    """
    img  = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")

    w, h = img.size
    font = _get_font(14)

    for det in detections:
        bbox       = det.get("bbox", [0, 0, 1, 1])
        label      = det.get("label", "unknown").title()
        category   = det.get("category", "other")
        confidence = det.get("confidence", 0.0)

        # ── Determine colour ───────────────────────────────────────────────
        if category == "plastic_waste":
            recyclable = det.get("recyclable")
            if recyclable is True:
                colour = CATEGORY_COLOURS["recyclable"]
            elif recyclable is False:
                colour = CATEGORY_COLOURS["non_recyclable"]
            else:
                colour = CATEGORY_COLOURS["plastic_waste"]
        else:
            colour = CATEGORY_COLOURS.get(category, CATEGORY_COLOURS["other"])

        # ── Convert normalised coords → pixel coords ───────────────────────
        x1 = int(bbox[0] * w)
        y1 = int(bbox[1] * h)
        x2 = int(bbox[2] * w)
        y2 = int(bbox[3] * h)

        # Clamp to image bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        # ── Draw rectangle ─────────────────────────────────────────────────
        box_colour_semi = colour[:3] + (200,)   # slightly transparent fill
        draw.rectangle([x1, y1, x2, y2], outline=colour, width=BOX_LINE_WIDTH)

        # Subtle filled background (very low alpha)
        draw.rectangle([x1, y1, x2, y2], fill=colour[:3] + (25,))

        # ── Build label string ─────────────────────────────────────────────
        risk = det.get("risk_level", "")
        if risk:
            label_text = f"{label}  [{risk} Risk]  {confidence:.0%}"
        else:
            label_text = f"{label}  {confidence:.0%}"

        # ── Draw label background ──────────────────────────────────────────
        try:
            bbox_txt = font.getbbox(label_text)
            txt_w    = bbox_txt[2] - bbox_txt[0]
            txt_h    = bbox_txt[3] - bbox_txt[1]
        except AttributeError:
            txt_w, txt_h = font.getsize(label_text)

        lx1 = x1
        ly1 = max(0, y1 - txt_h - LABEL_PADDING * 2)
        lx2 = x1 + txt_w + LABEL_PADDING * 2
        ly2 = y1

        draw.rectangle([lx1, ly1, lx2, ly2], fill=colour[:3] + (220,))
        draw.text(
            (lx1 + LABEL_PADDING, ly1 + LABEL_PADDING // 2),
            label_text,
            fill=(255, 255, 255),
            font=font,
        )

    return img


# ── Save + Encode Helpers ─────────────────────────────────────────────────────

def save_processed_image(img: Image.Image, output_dir: str, original_filename: str) -> str:
    """
    Save the annotated image to disk.
    Returns the relative path (relative to the Flask static folder).
    """
    os.makedirs(output_dir, exist_ok=True)
    stem     = Path(original_filename).stem
    out_name = f"processed_{stem}.jpg"
    out_path = os.path.join(output_dir, out_name)
    img.save(out_path, "JPEG", quality=90)
    logger.info("Saved processed image → %s", out_path)
    return out_name


def image_to_base64(img: Image.Image) -> str:
    """
    Encode a PIL Image to a base64 JPEG string for inline <img src> embedding.
    """
    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


# ── Main Entry Point ──────────────────────────────────────────────────────────

def process_image(image_path: str, detections: list[dict], output_dir: str) -> dict:
    """
    Full image-processing pipeline:
      1. Draw bounding boxes
      2. Save to disk
      3. Return base64 preview + saved filename

    Args:
        image_path:  Absolute path to the original uploaded image.
        detections:  List of detection dicts from ai_analyzer.
        output_dir:  Absolute path to the 'processed' output directory.

    Returns:
        {
            "filename":       "processed_example.jpg",
            "base64_preview": "data:image/jpeg;base64,..."
        }
    """
    annotated = draw_bounding_boxes(image_path, detections)
    filename  = save_processed_image(annotated, output_dir, os.path.basename(image_path))
    b64       = image_to_base64(annotated)

    return {
        "filename":       filename,
        "base64_preview": f"data:image/jpeg;base64,{b64}",
    }
