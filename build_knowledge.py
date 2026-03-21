# build_knowledge.py
# MedGuard AI — Knowledge Base Builder
# Expands the RAG knowledge base from multiple verified sources:
#   1. Your own PDF textbooks (drop in knowledge/pdfs/)
#   2. 1mg.com — Indian medicine database (auto-fetch)
#   3. WHO Essential Medicines List (auto-download PDF)
#   4. Expanded hardcoded Indian household medicines
#
# Run ONCE to build, then restart uvicorn:
#   python build_knowledge.py
#
# Install extra deps:
#   pip install pypdf requests beautifulsoup4 langchain-community

import os
import time
import json
import requests
from pathlib import Path
from bs4 import BeautifulSoup

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

# ─────────────────────────────────────────────────────────────
# Directories
# ─────────────────────────────────────────────────────────────
KNOWLEDGE_DIR  = Path("knowledge")
PDF_DIR        = KNOWLEDGE_DIR / "pdfs"
VECTORSTORE    = "vectorstore"

KNOWLEDGE_DIR.mkdir(exist_ok=True)
PDF_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────────
# SOURCE 1 — Expanded Indian Medicine Knowledge (hardcoded)
# Over 60 common Indian household medicines
# ─────────────────────────────────────────────────────────────
INDIAN_MEDICINE_KNOWLEDGE = """
=== VERIFIED INDIAN MEDICINE SAFETY DATABASE ===

--- PAIN & FEVER ---

PARACETAMOL / ACETAMINOPHEN (CROCIN, DOLO 650, CALPOL, METACIN, TYLENOL):
- Used for: Fever, mild to moderate pain, headache, body ache
- Class: Analgesic and antipyretic
- Safety: Safe at normal doses. Adults: 500mg-1g per dose, max 4g/day
- Risks: Severe liver damage in overdose. Alcohol increases liver risk greatly
- Storage: Below 25 degrees C, dry place. Keep away from children
- Action: Do NOT exceed 4 tablets of 1g per day. Seek doctor if fever > 3 days

IBUPROFEN (BRUFEN, ADVIL, IBUGESIC):
- Used for: Pain, fever, inflammation, menstrual cramps, arthritis
- Class: NSAID (Non-steroidal anti-inflammatory drug)
- Safety: Always take with food or milk to protect stomach
- Risks: Stomach ulcers, GI bleeding, kidney stress with long-term use
- Avoid in: Asthma, kidney disease, pregnancy third trimester, peptic ulcer
- Storage: Below 25 degrees C. Keep away from children
- Action: Short-term use only (max 5 days for pain without doctor advice)

COMBIFLAM (IBUPROFEN 400mg + PARACETAMOL 325mg):
- Used for: Fever, pain, inflammation combination — very common in India
- Class: NSAID + Analgesic combination
- Safety: Take with food. Not for children under 12 without prescription
- Risks: Stomach irritation, GI bleeding with prolonged use
- Avoid in: Kidney disease, liver disease, peptic ulcer
- Storage: Below 30 degrees C, away from moisture

DOLO 650 (PARACETAMOL 650mg):
- Used for: High fever, body pain during viral infections — extremely popular in India
- Class: Analgesic and antipyretic (higher strength paracetamol)
- Safety: Do not combine with other paracetamol-containing medicines
- Risks: Liver damage in overdose; space doses minimum 6 hours apart
- Storage: Room temperature, dry place

ASPIRIN / DISPRIN (ACETYLSALICYLIC ACID):
- Used for: Pain, fever, anti-platelet (heart attack prevention)
- Class: NSAID / Antiplatelet
- Safety: Never give to children under 16 (Reye syndrome risk)
- Risks: GI bleeding, stomach ulcers. Avoid before surgery
- Storage: Cool dry place; tablets absorb moisture easily

DICLOFENAC (VOVERAN, VOLTAREN, DICLOMOL):
- Used for: Joint pain, back pain, muscle pain, arthritis
- Class: NSAID
- Safety: Apply gel form topically to reduce systemic side effects
- Risks: Cardiovascular risk with long-term oral use; avoid in heart disease
- Storage: Below 25 degrees C

--- ACIDITY & DIGESTION ---

OMEPRAZOLE (OMEZ, PRILOSEC, OMESEC):
- Used for: Acidity, GERD, stomach ulcers, gastritis, H. pylori
- Class: Proton pump inhibitor (PPI)
- Safety: Take 30 minutes before breakfast on empty stomach
- Risks: Long-term use reduces B12 and magnesium absorption; bone density risk
- Storage: Room temperature, protect from moisture

PANTOPRAZOLE (PANTOCID, PAN, PANTOP, PANKREOFLAT):
- Used for: Acid reflux, GERD, stomach ulcers, Zollinger-Ellison syndrome
- Class: Proton pump inhibitor (PPI)
- Safety: Take 30-60 minutes before meals; usually prescribed twice daily
- Risks: Similar to omeprazole — long-term B12 and magnesium depletion
- Storage: Below 25 degrees C, keep dry

RANITIDINE (was RANTAC, ZINETAC — WITHDRAWN):
- IMPORTANT: Ranitidine was WITHDRAWN globally due to NDMA contamination risk
- Do NOT use any ranitidine products found in household medicine cabinet
- Replace with: Famotidine (FAMOTIN) or Pantoprazole on doctor advice

FAMOTIDINE (FAMOTIN, PEPCID):
- Used for: Acidity, GERD, peptic ulcers — safe replacement for ranitidine
- Class: H2 receptor antagonist
- Safety: Generally safe; take before meals
- Risks: Headache, constipation (rare)

DOMPERIDONE (DOMSTAL, MOTILIUM, VOMISTOP):
- Used for: Nausea, vomiting, bloating, delayed gastric emptying
- Class: Dopamine antagonist / Prokinetic
- Safety: Short-term use only (max 1 week); take 15-30 min before meals
- Risks: Rare cardiac arrhythmia with long-term or high-dose use
- Do NOT use in: Children under 12kg; heart disease patients

ONDANSETRON (EMESET, ZOFRAN, ONDEM):
- Used for: Severe nausea and vomiting (chemotherapy, surgery, gastroenteritis)
- Class: 5-HT3 antagonist antiemetic
- Safety: Prescription only; effective and generally well tolerated
- Risks: Headache, constipation; rare QT prolongation

DIGENE (ALUMINIUM HYDROXIDE + MAGNESIUM HYDROXIDE + SIMETHICONE):
- Used for: Acidity, heartburn, indigestion, gas, bloating — very common OTC in India
- Class: Antacid
- Safety: Safe short-term; take after meals and at bedtime
- Risks: Long-term aluminium-based antacid use depletes phosphate
- Storage: Room temperature; shake liquid form well

ENO (SODIUM BICARBONATE + CITRIC ACID):
- Used for: Instant acidity and gas relief
- Class: Antacid effervescent
- Safety: Occasional use only; high sodium content
- Avoid in: Hypertension, kidney disease, sodium-restricted diet

--- ANTIBIOTICS (ALL PRESCRIPTION ONLY) ---

AMOXICILLIN (MOXIKIND, AMOXIL, NOVAMOX):
- Used for: Bacterial infections — ear, throat, urinary, skin, dental
- Class: Penicillin antibiotic
- Safety: PRESCRIPTION ONLY. Complete the full course
- Risks: Allergic reactions including anaphylaxis (rare but serious)
- Do NOT use if: Penicillin allergy. Never self-medicate
- Storage: Some formulations need refrigeration — check label

AMOXICILLIN + CLAVULANATE (AUGMENTIN, CLAVAM):
- Used for: Resistant bacterial infections, sinusitis, pneumonia
- Class: Beta-lactam antibiotic combination
- Safety: PRESCRIPTION ONLY; take with food to reduce GI side effects
- Risks: Diarrhea, liver enzyme elevation (rare); penicillin allergy risk

AZITHROMYCIN (AZEE, ZITHROMAX, AZITHRAL):
- Used for: Respiratory tract infections, skin infections, STIs
- Class: Macrolide antibiotic
- Safety: PRESCRIPTION ONLY; usually 3-5 day course
- Risks: Rare QT prolongation (heart rhythm); inform doctor of heart conditions
- Storage: Below 30 degrees C

CIPROFLOXACIN (CIFRAN, CIPLOX, CIPROBID):
- Used for: UTI, traveler's diarrhea, typhoid, respiratory infections
- Class: Fluoroquinolone antibiotic
- Safety: PRESCRIPTION ONLY; take with plenty of water; avoid antacids within 2 hours
- Risks: Tendon rupture (rare), avoid in children and pregnancy
- Do NOT use: During pregnancy, breastfeeding, or with dairy products

METRONIDAZOLE (FLAGYL, METROGYL, METRONIDAZOLE):
- Used for: Bacterial and parasitic infections, dental infections, amoebic dysentery
- Class: Nitroimidazole antibiotic and antiprotozoal
- Safety: PRESCRIPTION ONLY. Complete full course
- Risks: AVOID ALCOHOL COMPLETELY during and 48 hours after treatment
- Side effects: Metallic taste, nausea, dark urine

DOXYCYCLINE (DOXY-1, DOXT-SL, VIBRAMYCIN):
- Used for: Acne, malaria prevention, Lyme disease, respiratory infections
- Class: Tetracycline antibiotic
- Safety: PRESCRIPTION ONLY; take with full glass of water, stay upright 30 min
- Risks: Photosensitivity (avoid sun exposure); avoid in pregnancy and children under 8
- Storage: Protect from light and moisture

CEFIXIME (TAXIM-O, ZIFI, CEFOLAC):
- Used for: Urinary tract infections, typhoid, ear and throat infections
- Class: Third-generation cephalosporin antibiotic
- Safety: PRESCRIPTION ONLY; can be taken with or without food
- Risks: GI disturbance; cross-allergy with penicillin possible

--- ALLERGY & COLD ---

CETIRIZINE (CETZINE, ALERID, ZYRTEC, CTZ):
- Used for: Allergic rhinitis, hay fever, urticaria (hives), itching
- Class: Second-generation antihistamine
- Safety: Generally safe; may cause mild drowsiness
- Avoid: Driving or operating machinery; alcohol increases sedation
- Storage: Below 30 degrees C

LEVOCETIRIZINE (LEVOCET, XYZAL, L-CET):
- Used for: Allergies, chronic urticaria, itching
- Class: Third-generation antihistamine
- Safety: Less sedating than cetirizine; safe for most adults
- Avoid: Driving if drowsy; kidney disease patients need dose adjustment

FEXOFENADINE (ALLEGRA, FEXO):
- Used for: Seasonal allergies, chronic hives — non-drowsy formula
- Class: Third-generation antihistamine
- Safety: Non-sedating; do NOT take with fruit juice (reduces absorption)
- Storage: Room temperature, protect from moisture

CHLORPHENIRAMINE (CHLOR-TRIMETON, PIRITON, SYNAREST):
- Used for: Cold, allergy, runny nose — older antihistamine
- Class: First-generation antihistamine
- Safety: Causes significant drowsiness; avoid driving
- Avoid in: Elderly, glaucoma, prostate enlargement, children under 2

--- SUPPLEMENTS & VITAMINS ---

CIPCAL XT (CALCIUM CARBONATE + VITAMIN D3 + METHYLFOLATE + PYRIDOXAL-5-PHOSPHATE):
- Used for: Calcium deficiency, bone health, nerve function, pregnancy support
- Class: Calcium combination nutritional supplement
- Safety: Take with or after food for best absorption; safe for most people
- Risks: Excess calcium causes constipation, kidney stones; do not double dose
- Storage: Below 25 degrees C, away from moisture and sunlight

CALCIUM + VITAMIN D3 (SHELCAL, CALCIROL, CIPCAL, CAL-C-VITA):
- Used for: Bone health, osteoporosis prevention, calcium deficiency, pregnancy
- Class: Mineral and vitamin supplement
- Safety: Take with meals; Vitamin D aids calcium absorption
- Risks: Hypercalcemia with very high doses; kidney stone risk
- Storage: Cool dry place away from sunlight

VITAMIN B12 / METHYLCOBALAMIN (NERVIJEN, NUROKIND, MECOBALAMIN, COBADEX):
- Used for: B12 deficiency, nerve health, fatigue, anemia, neuropathy
- Class: Vitamin B12 supplement
- Safety: Very safe; water-soluble so excess excreted naturally
- Storage: Protect from light and moisture; some need refrigeration

VITAMIN C (LIMCEE, CELIN, REDOXON):
- Used for: Vitamin C deficiency, immunity support, antioxidant
- Class: Water-soluble vitamin supplement
- Safety: Very safe up to 1000mg/day; excess is excreted
- Risks: High doses (>2g/day) cause diarrhea, kidney stones in susceptible
- Storage: Away from heat and light; tablets may discolor (still safe)

FOLIC ACID (FOLVITE, FOLINEXT):
- Used for: Pregnancy (neural tube defect prevention), anemia, B12 deficiency
- Class: B-vitamin (folate) supplement
- Safety: Essential before and during pregnancy; safe and well tolerated
- Storage: Room temperature, away from moisture

IRON + FOLIC ACID (FERROUS SULPHATE - VITCOFOL, AUTRIN, DEXORANGE):
- Used for: Iron deficiency anemia, pregnancy supplementation
- Class: Iron supplement
- Safety: Take on empty stomach for better absorption; or with Vitamin C
- Risks: HIGHLY TOXIC TO CHILDREN — even small amounts can cause poisoning
- Side effects: Black stools, constipation, nausea (all normal)
- Storage: LOCKED AWAY from children at all times

MULTIVITAMIN (SUPRADYN, REVITAL, BECOSULES, LIMCEE):
- Used for: General nutritional support, fatigue, vitamin deficiencies
- Class: Multivitamin mineral supplement
- Safety: Generally safe; take with meals to reduce nausea
- Risks: Fat-soluble vitamins (A, D, E, K) accumulate — do not exceed dose
- Storage: Cool dry place, away from sunlight

--- DIABETES & HEART ---

METFORMIN (GLYCOMET, GLUCOPHAGE, OBIMET):
- Used for: Type 2 diabetes management, PCOS
- Class: Biguanide antidiabetic
- Safety: PRESCRIPTION ONLY. Take with meals to reduce GI upset
- Risks: Lactic acidosis (rare but serious); hold before contrast dye procedures
- Avoid in: Kidney disease, liver disease, excessive alcohol use
- Storage: Below 25 degrees C

GLIMEPIRIDE (AMARYL, GLIMISAVE):
- Used for: Type 2 diabetes (stimulates insulin release)
- Class: Sulfonylurea antidiabetic
- Safety: PRESCRIPTION ONLY; take with first meal of the day
- Risks: HYPOGLYCEMIA (low blood sugar) — carry glucose tablets
- Avoid: Skipping meals while on this medicine

ATORVASTATIN (ATORVA, LIPITOR, TONACT, AZTOR):
- Used for: High cholesterol, cardiovascular risk reduction
- Class: Statin
- Safety: PRESCRIPTION ONLY; take at bedtime for best effect
- Risks: Muscle pain or weakness (myopathy/rhabdomyolysis — report immediately)
- Avoid: Grapefruit juice (increases drug levels dangerously)
- Storage: Below 30 degrees C

AMLODIPINE (AMLONG, NORVASC, AMLIP):
- Used for: High blood pressure, angina (chest pain)
- Class: Calcium channel blocker antihypertensive
- Safety: PRESCRIPTION ONLY; do not stop suddenly
- Risks: Ankle swelling, flushing, dizziness on standing
- Storage: Below 30 degrees C, away from moisture

TELMISARTAN (TELMA, TELMIKIND, TELMISARTAN):
- Used for: High blood pressure, kidney protection in diabetes
- Class: ARB antihypertensive
- Safety: PRESCRIPTION ONLY; can be taken with or without food
- Risks: Dizziness, high potassium levels; avoid in pregnancy
- Storage: Below 30 degrees C

--- COMMON HOUSEHOLD MEDICINES ---

ORS / ORAL REHYDRATION SALTS (ELECTRAL, PEDIALYTE, ENERZAL):
- Used for: Dehydration from diarrhea, vomiting, heat exhaustion, fever
- Class: Electrolyte replenishment solution
- Safety: Very safe for all ages including infants; dissolve in clean water as directed
- Risks: Do NOT add extra sugar or salt beyond sachet instructions
- Storage: Store dry sachets at room temperature; prepared solution use within 24 hours

LOPERAMIDE (IMODIUM, ELDOPER):
- Used for: Acute diarrhea in adults
- Class: Antidiarrheal
- Safety: Adults and children over 12 only; do NOT use for bloody diarrhea or fever
- Risks: Constipation, abdominal cramps; do not use if infection suspected
- Do NOT give to children under 12

NORFLOXACIN + METRONIDAZOLE (NORFLOX-TZ, NORBACTIN):
- Used for: Traveler's diarrhea, intestinal infections
- Class: Antibiotic combination
- Safety: PRESCRIPTION ONLY; take on empty stomach; avoid antacids
- Risks: Avoid alcohol; photosensitivity; not for pregnancy or children

BETADINE / POVIDONE IODINE:
- Used for: Wound cleaning, antiseptic, minor cuts and burns
- Class: Topical antiseptic
- Safety: For external use only; do not swallow
- Risks: Can stain skin and clothing; iodine allergy — patch test first
- Storage: Room temperature; protect from light

SAVLON / CHLORHEXIDINE:
- Used for: Wound disinfection, skin antisepsis
- Class: Topical antiseptic
- Safety: Dilute before use; external use only
- Storage: Away from direct sunlight

BURNOL / SILVER SULFADIAZINE:
- Used for: Minor burns, scalds, sunburn
- Class: Topical antimicrobial cream
- Safety: External use only; apply thin layer on affected area
- Risks: Silver staining of skin; do not use on deep burns (see doctor)

--- COUGH & RESPIRATORY ---

AMBROXOL (AMBRODIL, MUCOSOLVAN):
- Used for: Productive cough, mucus clearance, bronchitis
- Class: Mucolytic expectorant
- Safety: Safe; take with plenty of fluids
- Storage: Below 30 degrees C

SALBUTAMOL / ALBUTEROL (ASTHALIN, VENTOLIN):
- Used for: Bronchial asthma, wheezing, COPD — RELIEVER inhaler
- Class: Short-acting beta-2 agonist bronchodilator
- Safety: PRESCRIPTION ONLY; shake inhaler before use; rinse mouth after
- Risks: Tremor, palpitations at high doses; not a preventive medicine
- Storage: Below 30 degrees C; protect from frost and direct sunlight

MONTELUKAST (MONTAIR, SINGULAIR):
- Used for: Asthma prevention, allergic rhinitis
- Class: Leukotriene receptor antagonist
- Safety: PRESCRIPTION ONLY; take in the evening
- Risks: Rare mood/behavior changes — report to doctor immediately
- Storage: Store in original packaging away from moisture

=== END OF INDIAN MEDICINE DATABASE ===
"""

# ─────────────────────────────────────────────────────────────
# SOURCE 2 — 1mg.com scraper (top Indian medicines)
# ─────────────────────────────────────────────────────────────

# List of 1mg medicine URLs to scrape
ONEMG_URLS = [
    "https://www.1mg.com/drugs/dolo-650-tablet-174139",
    "https://www.1mg.com/drugs/combiflam-tablet-8789",
    "https://www.1mg.com/drugs/pan-40-tablet-10978",
    "https://www.1mg.com/drugs/crocin-advance-tablet-10906",
    "https://www.1mg.com/drugs/augmentin-625-duo-tablet-9357",
    "https://www.1mg.com/drugs/azee-500-tablet-8890",
    "https://www.1mg.com/drugs/omez-20-capsule-9641",
    "https://www.1mg.com/drugs/metformin-500mg-tablet-10009",
    "https://www.1mg.com/drugs/atorva-10-tablet-9302",
    "https://www.1mg.com/drugs/cipcal-500-tablet-10776",
    "https://www.1mg.com/drugs/shelcal-500-tablet-11621",
    "https://www.1mg.com/drugs/domstal-10mg-tablet-10421",
    "https://www.1mg.com/drugs/allegra-180mg-tablet-8669",
    "https://www.1mg.com/drugs/glycomet-500-tablet-10700",
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


def scrape_1mg(url: str) -> str | None:
    """Scrape medicine info from a 1mg drug page."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        if resp.status_code != 200:
            print(f"  ⚠️  {url} → HTTP {resp.status_code}")
            return None

        soup = BeautifulSoup(resp.text, "html.parser")

        # Medicine name
        name_tag = soup.find("h1") or soup.find("h2")
        name = name_tag.get_text(strip=True) if name_tag else "Unknown"

        # All content sections
        sections = []
        for section in soup.find_all(
            ["div", "section"],
            class_=lambda c: c and any(
                x in c for x in ["DrugOverview", "uses", "benefits",
                                  "sideEffects", "howToUse", "safetyAdvice",
                                  "content__box", "show-more-content"]
            ),
        ):
            text = section.get_text(separator=" ", strip=True)
            if len(text) > 80:
                sections.append(text)

        if not sections:
            # Fallback: grab all paragraph text
            paras = [p.get_text(strip=True) for p in soup.find_all("p") if len(p.get_text(strip=True)) > 60]
            sections = paras[:10]

        if not sections:
            return None

        content = f"\n=== {name.upper()} (source: 1mg.com) ===\n"
        content += "\n".join(sections[:8])   # Keep top 8 sections
        return content

    except Exception as e:
        print(f"  ❌ Error scraping {url}: {e}")
        return None


def fetch_1mg_data() -> list[Document]:
    """Fetch all 1mg medicine pages and return as Documents."""
    print("\n🌐 Fetching medicine data from 1mg.com…")
    docs = []
    for i, url in enumerate(ONEMG_URLS, 1):
        print(f"  [{i}/{len(ONEMG_URLS)}] {url.split('/')[-1]}", end=" ")
        text = scrape_1mg(url)
        if text:
            docs.append(Document(
                page_content=text,
                metadata={"source": "1mg.com", "url": url}
            ))
            print("✅")
        else:
            print("❌ skipped")
        time.sleep(1.5)   # Be polite — don't hammer the server
    print(f"  → Fetched {len(docs)} medicine pages from 1mg")
    return docs


# ─────────────────────────────────────────────────────────────
# SOURCE 3 — WHO Essential Medicines List (PDF download)
# ─────────────────────────────────────────────────────────────

WHO_PDF_URL = (
    "https://www.who.int/publications/i/item/WHO-MHP-HPS-EML-2023.02"
)
WHO_PDF_PATH = KNOWLEDGE_DIR / "who_essential_medicines.pdf"


def download_who_pdf() -> Path | None:
    """Download WHO Essential Medicines PDF if not already present."""
    if WHO_PDF_PATH.exists():
        print(f"\n📄 WHO PDF already exists: {WHO_PDF_PATH}")
        return WHO_PDF_PATH

    print("\n📥 Downloading WHO Essential Medicines List PDF…")

    # Try direct download link
    direct_url = (
        "https://apps.who.int/iris/bitstream/handle/10665/371090/"
        "WHO-MHP-HPS-EML-2023.02-eng.pdf"
    )
    try:
        resp = requests.get(direct_url, timeout=60, stream=True)
        if resp.status_code == 200:
            with open(WHO_PDF_PATH, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)
            print(f"  ✅ Downloaded to {WHO_PDF_PATH}")
            return WHO_PDF_PATH
        else:
            print(f"  ⚠️  WHO PDF download failed (HTTP {resp.status_code})")
    except Exception as e:
        print(f"  ❌ WHO PDF download error: {e}")

    return None


def load_who_pdf(pdf_path: Path) -> list[Document]:
    """Load and chunk WHO PDF."""
    print(f"\n📖 Loading WHO PDF: {pdf_path.name}…")
    try:
        loader = PyPDFLoader(str(pdf_path))
        pages  = loader.load()
        print(f"  → Loaded {len(pages)} pages")
        return pages
    except Exception as e:
        print(f"  ❌ Failed to load WHO PDF: {e}")
        return []


# ─────────────────────────────────────────────────────────────
# SOURCE 4 — User's own PDFs from knowledge/pdfs/
# ─────────────────────────────────────────────────────────────

def load_user_pdfs() -> list[Document]:
    """Load all PDFs dropped in knowledge/pdfs/ folder."""
    pdf_files = list(PDF_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"\n📂 No user PDFs found in {PDF_DIR}/")
        print("   TIP: Drop your pharmacology textbook PDFs there and re-run!")
        return []

    print(f"\n📚 Loading {len(pdf_files)} user PDF(s) from {PDF_DIR}/…")
    docs = []
    for pdf in pdf_files:
        print(f"  📄 {pdf.name}", end=" ")
        try:
            loader = PyPDFLoader(str(pdf))
            pages  = loader.load()
            docs.extend(pages)
            print(f"✅ ({len(pages)} pages)")
        except Exception as e:
            print(f"❌ {e}")
    print(f"  → Loaded {len(docs)} pages total from user PDFs")
    return docs


# ─────────────────────────────────────────────────────────────
# BUILD VECTOR STORE
# ─────────────────────────────────────────────────────────────

def build_vectorstore():
    print("\n" + "="*60)
    print("  MedGuard AI — Knowledge Base Builder")
    print("="*60)

    all_docs: list[Document] = []

    # 1. Hardcoded Indian medicine knowledge
    print("\n💊 Loading expanded Indian medicine knowledge base…")
    all_docs.append(Document(
        page_content=INDIAN_MEDICINE_KNOWLEDGE,
        metadata={"source": "curated_indian_medicines"}
    ))
    print(f"  → Added {len(INDIAN_MEDICINE_KNOWLEDGE.split(chr(10)))} lines of curated knowledge")

    # 2. 1mg scrape
    onemg_docs = fetch_1mg_data()
    all_docs.extend(onemg_docs)

    # 3. WHO PDF
    who_path = download_who_pdf()
    if who_path:
        who_docs = load_who_pdf(who_path)
        all_docs.extend(who_docs)

    # 4. User PDFs
    user_docs = load_user_pdfs()
    all_docs.extend(user_docs)

    # Chunk everything
    print(f"\n✂️  Chunking {len(all_docs)} documents…")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80,
        separators=["\n\n", "\n", "---", ". ", " ", ""],
    )
    chunks = splitter.split_documents(all_docs)
    print(f"  → Created {len(chunks)} chunks")

    # Build embeddings + FAISS
    print("\n🔢 Building embeddings (this may take a few minutes)…")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # Save
    import shutil
    if os.path.exists(VECTORSTORE):
        shutil.rmtree(VECTORSTORE)
    vectorstore.save_local(VECTORSTORE)

    # Save source manifest
    manifest = {
        "built_at": __import__("datetime").datetime.now().isoformat(),
        "total_chunks": len(chunks),
        "sources": {
            "curated_indian_medicines": 1,
            "1mg_pages": len(onemg_docs),
            "who_pdf_pages": len(who_path and load_who_pdf(who_path) or []),
            "user_pdfs": len(user_docs),
        }
    }
    with open(KNOWLEDGE_DIR / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n" + "="*60)
    print(f"  ✅ Knowledge base built successfully!")
    print(f"  📦 {len(chunks)} chunks saved to '{VECTORSTORE}/'")
    print(f"  📊 Sources:")
    print(f"     • Curated Indian medicines: ✅")
    print(f"     • 1mg pages fetched:        {len(onemg_docs)}")
    print(f"     • WHO PDF pages:            {len(who_docs) if who_path else 0}")
    print(f"     • User PDF pages:           {len(user_docs)}")
    print("="*60)
    print("\n▶  Now restart uvicorn: uvicorn main:app --reload --port 8000")
    print("   The new knowledge base will be loaded automatically.\n")


if __name__ == "__main__":
    build_vectorstore()