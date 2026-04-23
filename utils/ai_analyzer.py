"""
utils/ai_analyzer.py
--------------------
Handles all AI-powered analysis using the Anthropic Claude Vision API.
This module is designed to be modular — swap out the API client easily.

Pipeline:
  1. Encode image → base64
  2. Send to Vision API with a structured prompt
  3. Parse JSON response into detection objects
  4. Classify plastics (recyclable / non-recyclable)
  5. Simulate/analyze marine animal health
  6. Generate final summary
"""

import os
import base64
import json
import re
import logging
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

# ── API Configuration ─────────────────────────────────────────────────────────

ANTHROPIC_API_URL = "https://chat.ivislabs.in/api/chat/completions"
ANTHROPIC_MODEL   = "llama3.2-vision:latest"   # supports vision

# ── Recycling Knowledge Base ──────────────────────────────────────────────────

RECYCLING_GUIDE = {
    "plastic_bottle": {
        "recyclable": True,
        "type": "PET (Type 1)",
        "suggestions": [
            "Rinse thoroughly before placing in recycling bin.",
            "Remove caps — they're often a different plastic type.",
            "Can be repurposed into polyester fibre or new bottles.",
            "Check local recycling symbol — most curbside programs accept PET.",
        ],
    },
    "plastic_bag": {
        "recyclable": False,
        "type": "LDPE (Type 4)",
        "suggestions": [
            "Do NOT place in standard recycling bins — clogs sorting machinery.",
            "Return to supermarket plastic-bag drop-off points.",
            "Reuse as bin liners before discarding.",
            "Switch to reusable cloth bags to prevent future pollution.",
        ],
    },
    "fishing_net": {
        "recyclable": True,
        "type": "Nylon / Polyamide",
        "suggestions": [
            "Contact ghost-gear recovery programs (e.g., Net-Works, Healthy Seas).",
            "Nets can be recycled into ECONYL® regenerated nylon.",
            "Report derelict nets to local fisheries management authority.",
            "Some manufacturers take back old nets for closed-loop recycling.",
        ],
    },
    "plastic_wrapper": {
        "recyclable": False,
        "type": "Multi-layer film",
        "suggestions": [
            "Multi-layer films are rarely recyclable through standard streams.",
            "TerraCycle runs specialist programmes for flexible packaging.",
            "Choose products with mono-material packaging where possible.",
        ],
    },
    "foam_container": {
        "recyclable": False,
        "type": "EPS (Expanded Polystyrene)",
        "suggestions": [
            "Rarely accepted in kerbside recycling — check local authority.",
            "Specialist EPS compactors exist at some transfer stations.",
            "Avoid single-use foam; opt for paper or reusable containers.",
        ],
    },
    "rope": {
        "recyclable": True,
        "type": "Polypropylene / Nylon",
        "suggestions": [
            "Polypropylene rope can be recycled at specialist plastic recyclers.",
            "Cut into small pieces to avoid tangling in machinery.",
            "Fishing industry rope take-back schemes exist in many ports.",
        ],
    },
    "default_plastic": {
        "recyclable": False,
        "type": "Unknown plastic",
        "suggestions": [
            "Identify plastic type via resin code (number in triangle).",
            "Types 1 (PET) and 2 (HDPE) are most widely recyclable.",
            "When in doubt, keep it out of recycling to avoid contamination.",
            "Contact your local waste authority for guidance.",
        ],
    },
}

# ── Marine Health Simulation Database ────────────────────────────────────────

HEALTH_INDICATORS = {
    "turtle": {
        "common_issues": ["fibropapillomatosis (tumours)", "entanglement injuries", "ingested plastic"],
        "visual_clues":  ["unusual growths on skin/eyes", "shell deformities", "emaciation"],
        "risk_baseline": "Medium",
    },
    "fish": {
        "common_issues": ["skin lesions from pollution", "skeletal deformities", "parasitic infection"],
        "visual_clues":  ["discolouration", "fin erosion", "unusual swimming posture"],
        "risk_baseline": "Low",
    },
    "shark": {
        "common_issues": ["hook injuries", "net entanglement wounds", "fin damage"],
        "visual_clues":  ["visible wounds", "missing fins", "abnormal body curvature"],
        "risk_baseline": "Low",
    },
    "dolphin": {
        "common_issues": ["morbillivirus", "entanglement scars", "toxin accumulation"],
        "visual_clues":  ["skin lesions", "abnormal behaviour", "unusual body markings"],
        "risk_baseline": "Medium",
    },
    "whale": {
        "common_issues": ["ship-strike injuries", "entanglement in gear", "emaciation"],
        "visual_clues":  ["propeller scars", "rope around body", "visible ribs"],
        "risk_baseline": "High",
    },
    "coral": {
        "common_issues": ["bleaching from thermal stress", "algae overgrowth", "crown-of-thorns damage"],
        "visual_clues":  ["white patches", "unusual colouration", "tissue loss"],
        "risk_baseline": "High",
    },
    "default_animal": {
        "common_issues": ["pollution stress", "habitat degradation"],
        "visual_clues":  ["abnormal colouration", "unusual behaviour"],
        "risk_baseline": "Low",
    },
}

# ── Helper Functions ──────────────────────────────────────────────────────────

def encode_image_base64(image_path: str) -> tuple[str, str]:
    """
    Read an image file from disk and return (base64_string, media_type).
    Supports JPEG, PNG, GIF, WEBP.
    """
    ext = Path(image_path).suffix.lower()
    media_type_map = {
        ".jpg":  "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png":  "image/png",
        ".gif":  "image/gif",
        ".webp": "image/webp",
    }
    media_type = media_type_map.get(ext, "image/jpeg")

    with open(image_path, "rb") as f:
        encoded = base64.standard_b64encode(f.read()).decode("utf-8")

    return encoded, media_type


def call_vision_api(image_path: str, prompt: str) -> str:
    """
    Send an image + prompt to the Anthropic Claude Vision API.
    Returns the raw text response.

    To swap APIs: replace this function body with your preferred client
    (OpenAI, Google Gemini, Roboflow, etc.) while keeping the same signature.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY is not set in environment variables.")

    image_data, media_type = encode_image_base64(image_path)

    headers = {
        "x-api-key":         api_key,
        "anthropic-version": "2023-06-01",
        "content-type":      "application/json",
    }

    payload = {
        "model":      ANTHROPIC_MODEL,
        "max_tokens": 2048,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type":   "image",
                        "source": {
                            "type":       "base64",
                            "media_type": media_type,
                            "data":       image_data,
                        },
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }

    response = requests.post(ANTHROPIC_API_URL, headers=headers, json=payload, timeout=60)
    response.raise_for_status()
    result = response.json()
    return result["content"][0]["text"]


def extract_json_from_response(raw_text: str) -> dict:
    """
    Robustly extract a JSON object from an LLM response that may contain
    markdown fences, prose before/after, or whitespace.
    """
    # 1. Try extracting from ```json ... ``` fences
    fence_match = re.search(r"```(?:json)?\s*([\s\S]+?)```", raw_text)
    if fence_match:
        candidate = fence_match.group(1).strip()
    else:
        # 2. Try finding the outermost { ... } block
        start = raw_text.find("{")
        end   = raw_text.rfind("}")
        if start != -1 and end != -1:
            candidate = raw_text[start : end + 1]
        else:
            raise ValueError(f"No JSON found in response:\n{raw_text[:500]}")

    return json.loads(candidate)


# ── Detection Step ────────────────────────────────────────────────────────────

DETECTION_PROMPT = """
You are an expert marine biologist and environmental scientist analysing an underwater photograph.

Carefully examine the image and identify ALL visible objects. For each object provide:
- A descriptive label (e.g. "sea turtle", "plastic bottle", "fishing net")
- The category: "marine_animal" or "plastic_waste" (use "other" if neither fits)
- A bounding box as normalised coordinates [x_min, y_min, x_max, y_max] where
  0.0 is the top-left corner and 1.0 is the bottom-right corner of the image.
- A confidence score between 0.0 and 1.0
- For marine animals: note any visible health concerns (or "none observed")
- For plastics: identify the specific type (e.g. "plastic bottle", "fishing net")

Return ONLY valid JSON matching this exact schema — no prose, no markdown fences:
{
  "detections": [
    {
      "label":        "string",
      "category":     "marine_animal | plastic_waste | other",
      "bbox":         [x_min, y_min, x_max, y_max],
      "confidence":   0.95,
      "health_note":  "string (marine animals only, else null)",
      "plastic_type": "string (plastics only, else null)"
    }
  ]
}
"""


def detect_objects(image_path: str) -> list[dict]:
    """
    Step 1 & 2: Call the Vision API and parse detected objects.
    Returns a list of detection dicts.
    """
    try:
        raw = call_vision_api(image_path, DETECTION_PROMPT)
        data = extract_json_from_response(raw)
        detections = data.get("detections", [])
        logger.info("Detected %d objects", len(detections))
        return detections
    except Exception as exc:
        logger.error("Detection failed: %s", exc)
        raise


# ── Classification Steps ──────────────────────────────────────────────────────

def classify_plastic(detection: dict) -> dict:
    """
    Step 4: Augment a plastic_waste detection with recycling information.
    Matches against the knowledge base; falls back to 'default_plastic'.
    """
    plastic_type = (detection.get("plastic_type") or detection.get("label", "")).lower()

    # Find best match in knowledge base
    guide_entry = RECYCLING_GUIDE["default_plastic"]
    for key in RECYCLING_GUIDE:
        if key in plastic_type or plastic_type in key:
            guide_entry = RECYCLING_GUIDE[key]
            break

    return {
        **detection,
        "recyclable":        guide_entry["recyclable"],
        "plastic_material":  guide_entry["type"],
        "recycling_tips":    guide_entry["suggestions"],
    }


def analyze_marine_animal(detection: dict) -> dict:
    """
    Step 5: Augment a marine_animal detection with simulated health analysis.
    Uses health_note from Vision API + species-specific knowledge base.
    """
    label      = detection.get("label", "").lower()
    health_note = detection.get("health_note", "none observed") or "none observed"

    # Find species in knowledge base
    species_info = HEALTH_INDICATORS["default_animal"]
    for key in HEALTH_INDICATORS:
        if key in label:
            species_info = HEALTH_INDICATORS[key]
            break

    # Determine risk level
    health_note_lower = health_note.lower()
    concern_keywords  = ["wound", "injury", "lesion", "tumour", "deform", "entangl",
                         "bleed", "scar", "abnormal", "missing", "discolour", "pale"]

    if any(kw in health_note_lower for kw in concern_keywords):
        risk_level = "High"
        health_status = "Abnormality detected — professional assessment recommended."
    elif health_note_lower in ("none observed", "healthy", "normal", ""):
        risk_level = species_info["risk_baseline"]
        health_status = "No immediate concerns observed in this image."
    else:
        risk_level = "Medium"
        health_status = f"Possible concern noted: {health_note}"

    return {
        **detection,
        "risk_level":      risk_level,
        "health_status":   health_status,
        "common_diseases": species_info["common_issues"],
        "visual_clues":    species_info["visual_clues"],
    }


# ── Categorisation ────────────────────────────────────────────────────────────

def categorise_detections(detections: list[dict]) -> dict:
    """
    Step 3 + 4 + 5: Split detections into marine animals and plastics,
    then enrich each group with domain analysis.
    """
    marine_animals = []
    plastics       = []
    others         = []

    for det in detections:
        cat = det.get("category", "other")
        if cat == "marine_animal":
            marine_animals.append(analyze_marine_animal(det))
        elif cat == "plastic_waste":
            plastics.append(classify_plastic(det))
        else:
            others.append(det)

    return {
        "marine_animals": marine_animals,
        "plastics":       plastics,
        "others":         others,
    }


# ── Summary Step ─────────────────────────────────────────────────────────────

def generate_summary(image_path: str, categorised: dict) -> str:
    """
    Step 6: Generate a human-readable AI summary of the full image analysis.
    """
    n_animals  = len(categorised["marine_animals"])
    n_plastics = len(categorised["plastics"])

    animal_labels  = [a["label"] for a in categorised["marine_animals"]]
    plastic_labels = [p["label"] for p in categorised["plastics"]]
    high_risk      = [a["label"] for a in categorised["marine_animals"] if a.get("risk_level") == "High"]

    context_prompt = f"""
You are an expert marine biologist writing a concise professional report for conservationists.

Based on this underwater image analysis:
- Marine animals detected ({n_animals}): {', '.join(animal_labels) if animal_labels else 'none'}
- Plastic waste detected ({n_plastics}): {', '.join(plastic_labels) if plastic_labels else 'none'}
- Animals at HIGH risk: {', '.join(high_risk) if high_risk else 'none'}

Write a 3–5 sentence summary covering:
1. Overall ecological health of this underwater scene
2. Severity of plastic pollution present
3. Immediate conservation concerns (if any)
4. One actionable recommendation

Be factual, concise, and empathetic. Do not use bullet points — write flowing prose.
"""
    try:
        summary = call_vision_api(image_path, context_prompt)
        # Clean up any accidental markdown from the summary
        summary = re.sub(r"\*+", "", summary).strip()
        return summary
    except Exception as exc:
        logger.warning("Summary generation failed: %s", exc)
        return (
            f"Analysis complete. Detected {n_animals} marine animal(s) and "
            f"{n_plastics} plastic waste item(s). "
            "Please review individual detections for detailed findings."
        )


# ── Public Pipeline Entry Point ───────────────────────────────────────────────

def run_full_analysis(image_path: str) -> dict:
    """
    Master pipeline function called by the Flask route.
    Returns a structured dict with all analysis results.
    """
    logger.info("Starting analysis for: %s", image_path)

    # Step 1 & 2: Detect
    detections = detect_objects(image_path)

    # Step 3, 4, 5: Categorise + enrich
    categorised = categorise_detections(detections)

    # Step 6: Summarise
    summary = generate_summary(image_path, categorised)

    return {
        "detections":     detections,          # raw list for bounding-box drawing
        "marine_animals": categorised["marine_animals"],
        "plastics":       categorised["plastics"],
        "others":         categorised["others"],
        "summary":        summary,
    }
