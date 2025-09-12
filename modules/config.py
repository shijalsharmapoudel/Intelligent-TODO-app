# modules/config.py
import os
import os.path as _p

# ── App identity ────────────────────────────────────────────────────────────────
APP_TITLE = "AI-Powered To-Do"

# ── Storage (persist across sessions) ───────────────────────────────────────────
APP_DIR = _p.join(os.path.expanduser("~"), ".ai_todo")
os.makedirs(APP_DIR, exist_ok=True)
TASKS_FILE  = _p.join(APP_DIR, "tasks.json")
LABELS_FILE = _p.join(APP_DIR, "labels.json")

# ── Categories / priorities ────────────────────────────────────────────────────
DEFAULT_CATEGORIES = [
    "Health", "Work", "Personal", "Finance", "Study",
    "Fitness", "Shopping/Errands", "Travel", "Household", "Admin", "Other",
]
PRIORITY_ORDER = ["Low", "Medium", "High"]

# ── Gemini (no UI for key) ─────────────────────────────────────────────────────
DEFAULT_GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyCCeHf2us6IOFRtv3A5W-1iCbW42LXhy0I")  # keep keys out of code
GEMINI_MODEL = "gemini-1.5-flash"

# ── Pseudo-labeling (Gemini -> Local ML) ───────────────────────────────────────
AUTO_TRAIN_FROM_GEMINI = True              # learn from Gemini when used
GEMINI_AUTO_TRAIN_MIN_CONF = 0.70          # only learn if >= this confidence
GEMINI_PSEUDOLABEL_WEIGHT = 0.50           # weight for Gemini pseudo-labels

# ── Cold-start baseline (optional) ─────────────────────────────────────────────
ALLOW_SINGLE_CLASS_BASELINE = False        # keep False for strict 2-class training
SINGLE_CLASS_MIN_SAMPLES    = 3

# ── Auto-seed labels on app start (zero click) ─────────────────────────────────
AUTO_SEED_ON_START = True
SEED_ADD_COUNT     = 18                    # how many seeds to add at most
SEED_WEIGHT        = 0.90                  # seeds are strong but < user labels

# ── Local model behavior ───────────────────────────────────────────────────────
LOCAL_CONF_THRESHOLD = 0.55                # if local prob < this and keyword disagrees → use keyword
KEYWORD_OVERRIDE_ON_DISAGREEMENT = True    # allow keyword rescue on low local confidence

# ── Background Gemini learning (Hybrid only) ───────────────────────────────────
BG_GEMINI_LEARN_WHEN_LOCAL_UNSURE = True   # ping Gemini in background only when Local is weak
BG_GEMINI_TRIGGER_CONF            = 0.65   # if overall local confidence < this → background Gemini

# ── Let Gemini take over FINAL prediction when Local is weak (Hybrid only) ─────
USE_GEMINI_FOR_FINAL_PRED_WHEN_LOCAL_UNSURE = True  # if False, Local stays the final answer
FINAL_PRED_TRIGGER_CONF                      = 0.55 # if overall local conf < this, consider Gemini
FINAL_PRED_MIN_GEMINI_CONF                   = 0.70 # only switch if Gemini is at least this confident

# ── Regex rules (safety overrides) ─────────────────────────────────────────────
HEALTH_URGENT_PATTERNS = [
    r"\btake (your )?medicine\b",
    r"\bmeds?\b",
    r"\bdoctor\b|\bclinic\b|\bhospital\b|\bdentist\b|\bappointment\b",
    r"\bfever\b|\bpain\b|\bheadache\b|\bprescription\b",
    r"\bvaccine\b|\bshot\b|\brefill\b",
    r"\bdonate blood\b|\bblood donation\b",
]

# Broadened Shopping rule includes buy/purchase/milk/veggies/fruits etc.
KEYWORD_CATEGORY_RULES = [
    (r"\bdoctor|medicine|meds?|clinic|hospital|vaccine|dentist\b", "Health"),
    (r"\bexam|assignment|lecture|course|study|homework|thesis\b",   "Study"),
    (r"\bgym|workout|run|yoga|walk\b",                              "Fitness"),
    (r"\bflight|hotel|itinerary|visa|passport|train|bus\b",         "Travel"),
    (r"\brent|electricity|water bill|bank|tax|invoice|budget\b",    "Finance"),
    (r"\b(grocery|groceries|shopping|errand|pharmacy|buy|purchase|"
     r"milk|veggies?|vegetables?|fruits?)\b",                       "Shopping/Errands"),
    (r"\bclean|laundry|dishes|repair|fix|organize\b",               "Household"),
    (r"\bmeeting|deadline|presentation|deploy|ticket|jira|client\b","Work"),
    (r"\bform|renew|license|permit|registration|appointment\b",     "Admin"),
]
