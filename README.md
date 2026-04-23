# 🌊 OceanLens — Underwater Plastic & Marine Life Detection System

A production-ready Flask web application that uses **Anthropic Claude Vision AI**
to detect plastic waste and marine animals in underwater photographs, classify
plastics as recyclable/non-recyclable, assess marine animal health, and generate
a conservation report.

---

## 📁 Project Structure

```
underwater_detection/
├── app.py                        # Flask application & routes
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment variable template
├── .gitignore
│
├── utils/
│   ├── __init__.py
│   ├── ai_analyzer.py            # AI pipeline (Vision API calls, detection, analysis)
│   └── image_processor.py        # Bounding box drawing with PIL
│
├── templates/
│   ├── index.html                # Upload page
│   └── results.html              # Results display page
│
└── static/
    ├── uploads/                  # Original uploaded images (auto-created)
    └── processed/                # Annotated output images (auto-created)
```

---

## ⚙️ Setup Instructions

### 1. Clone / Download the project

```bash
git clone <repo-url>
cd underwater_detection
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# macOS / Linux:
source venv/bin/activate

# Windows:
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note for Linux/Docker:** `opencv-python-headless` is used instead of
> `opencv-python` to avoid GUI library dependencies in server environments.

### 4. Set your API key

```bash
cp .env.example .env
```

Open `.env` and add your Anthropic API key:

```
ANTHROPIC_API_KEY=sk-ant-...your-key-here...
FLASK_ENV=development
FLASK_SECRET_KEY=pick-any-long-random-string
```

Get your key at: https://console.anthropic.com/

### 5. Run the application

```bash
python app.py
```

### 6. Open in your browser

```
http://127.0.0.1:5000
```

---

## 🧠 How the AI Pipeline Works

```
Upload Image
     │
     ▼
┌─────────────────────────────────────────┐
│  Step 1 & 2: Vision API Detection       │
│  • Encode image to base64               │
│  • Send to Claude Vision with prompt    │
│  • Parse JSON → list of detections      │
│  • Each detection: label, category,     │
│    bounding box, confidence, notes      │
└──────────────────┬──────────────────────┘
                   │
         ┌─────────┴─────────┐
         ▼                   ▼
  Marine Animals         Plastic Waste
         │                   │
         ▼                   ▼
┌────────────────┐  ┌─────────────────────┐
│ Step 5: Health │  │ Step 4: Recycling   │
│ • Match species│  │ • Match plastic type│
│   knowledge DB │  │   knowledge base    │
│ • Risk scoring │  │ • Recyclable? Y/N   │
│   (Low/Med/Hi) │  │ • Disposal tips     │
└────────┬───────┘  └──────────┬──────────┘
         └──────────┬──────────┘
                    ▼
          ┌──────────────────┐
          │ Step 6: Summary  │
          │ LLM generates a  │
          │ conservation     │
          │ report in prose  │
          └──────────────────┘
                    │
                    ▼
          ┌──────────────────┐
          │ Image Processing │
          │ Draw bounding    │
          │ boxes with PIL   │
          │ Colour-coded by  │
          │ category & risk  │
          └──────────────────┘
```

---

## 🔌 Swapping the Vision API

The Vision API is isolated in `utils/ai_analyzer.py` in the `call_vision_api()`
function. To switch providers:

1. Replace the `call_vision_api()` function body only.
2. Keep the same function signature: `(image_path: str, prompt: str) → str`
3. Update the relevant environment variable name in `.env`.

**Example adapters:**

| Provider       | Key env var          | SDK/endpoint                         |
|----------------|----------------------|--------------------------------------|
| Anthropic      | `ANTHROPIC_API_KEY`  | `/v1/messages` (current)             |
| OpenAI GPT-4o  | `OPENAI_API_KEY`     | `openai.chat.completions.create()`   |
| Google Gemini  | `GOOGLE_API_KEY`     | `google.generativeai`                |
| Roboflow       | `ROBOFLOW_API_KEY`   | Inference SDK                        |

---

## 🎨 Bounding Box Colours

| Colour     | Meaning                       |
|------------|-------------------------------|
| 🟢 Teal    | Marine animal                 |
| 🟢 Green   | Recyclable plastic            |
| 🟠 Amber   | Non-recyclable plastic        |
| 🔴 Red     | Unclassified plastic waste    |
| 🟣 Purple  | Other detected object         |

---

## 📦 Dependencies

| Package                  | Purpose                                 |
|--------------------------|-----------------------------------------|
| Flask                    | Web framework                           |
| python-dotenv            | Load `.env` variables                   |
| requests                 | HTTP calls to Vision API                |
| opencv-python-headless   | Image processing (optional extensions)  |
| Pillow                   | Bounding box drawing                    |
| numpy                    | Numerical support                       |
| Werkzeug                 | Secure file handling (bundled w/ Flask) |

---

## 🚀 Production Deployment

For production, use Gunicorn behind Nginx:

```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:8000 app:app
```

Set `FLASK_ENV=production` and a strong `FLASK_SECRET_KEY` in your `.env`.

---

## ⚠️ Disclaimer

Marine health analysis is AI-simulated based on visual indicators.
Results should be validated by qualified marine biologists before
informing conservation or policy decisions.
