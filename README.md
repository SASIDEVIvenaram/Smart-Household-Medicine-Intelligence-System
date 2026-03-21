<div align="center">

<img src="https://img.shields.io/badge/MedGuard_AI-💊_Medicine_Safety-red?style=for-the-badge" />

# MedGuard AI
### Smart Household Medicine Intelligence System

*AI-powered medicine safety checker — scan strips, detect expiry, get personalised advice*

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-ff4b4b?style=flat-square&logo=streamlit)
![PaddleOCR](https://img.shields.io/badge/PaddleOCR-PP--OCRv4-blue?style=flat-square)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Detection-purple?style=flat-square)
![Groq](https://img.shields.io/badge/Groq-LLaMA_3.3_70B-orange?style=flat-square)
![SQLite](https://img.shields.io/badge/SQLite-Database-lightblue?style=flat-square&logo=sqlite)

</div>

---

## What it does

MedGuard AI lets users scan household medicine strips and get an instant AI safety report — personalised based on their health profile, current medicines, and allergies.

| Feature | Description |
|---|---|
| 🔬 **Scan Medicine** | Upload a medicine strip image — get expiry status, safety flags, and a full AI report |
| 💡 **Medicine Guide** | Look up any loose pill — dosage, disposal, interactions with your profile |
| 📋 **Scan History** | All past scans stored privately per user |
| 👤 **Health Profile** | Your conditions, medicines, and allergies personalise every AI response |
| 🔐 **Multi-user** | Separate login for each user — scan history is completely isolated |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| OCR | PaddleOCR PP-OCRv4 (4-rotation scanning) |
| Detection | YOLOv8 |
| LLM | Groq — LLaMA 3.3 70B Versatile |
| RAG | FAISS + HuggingFace sentence-transformers |
| Database | SQLite (7 tables, per-user isolation) |
| Knowledge base | Davis Drug Guide for Nurses + Indian medicine DB |

---

## Requirements

- Python **3.10 or 3.11** (recommended)
- A **Groq API key** — free at [console.groq.com](https://console.groq.com)

---

## Setup

### 1 — Clone the repository

```bash
git clone https://github.com/your-username/medicine.git
cd medicine
```

### 2 — Create a virtual environment

```bash
python -m venv myenv
```

Activate:

```bash
# Windows
myenv\Scripts\activate

# Mac / Linux
source myenv/bin/activate
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> ⏱ First install takes 5–10 minutes — PaddleOCR and PyTorch are large downloads.

### 4 — Set your Groq API key

**Windows PowerShell:**
```powershell
$env:GROQ_API_KEY = "gsk_your_key_here"
```

**Mac / Linux:**
```bash
export GROQ_API_KEY="gsk_your_key_here"
```

**Or** create a `.env` file in the project root:
```
GROQ_API_KEY=gsk_your_key_here
```

### 5 — Run the app

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## First Time Use

1. Click **Create account** and register with username, email, and password
2. Fill in your **health profile** — conditions, current medicines, allergies
3. Go to **Scan Medicine** and upload a medicine strip image
4. Get your personalised AI safety report instantly

---

## Project Structure

```
medicine/
├── app.py                # Streamlit frontend — main entry point
├── database.py           # SQLite database — all user data, 7 tables
├── auth.py               # Login / register / session management
├── med_profile.py        # Health profile setup and edit page
├── pillguide.py          # Medicine education / loose pill guide
├── pipeline.py           # Main scan orchestration
├── preprocessing.py      # Image preprocessing
├── detection.py          # YOLOv8 object detection
├── ocr.py                # PaddleOCR text extraction (4 rotations)
├── safety.py             # Rule-based safety evaluation
├── genai.py              # RAG + LLM safety report generation
├── build_knowledge.py    # Knowledge base builder (Davis Drug Guide)
├── requirements.txt      # All Python dependencies
└── shmis.db              # SQLite database (auto-created on first run)
```

---

## Notes

- `shmis.db` is created automatically on first run — no database setup needed
- Each user's scan history is completely private and isolated from other users
- The AI says "consult your doctor" at most once per report — it gives real, direct advice
- Groq API is **free** — get your key at [console.groq.com](https://console.groq.com)

---
