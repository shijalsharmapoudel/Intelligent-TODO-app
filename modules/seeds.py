# modules/seeds.py
from typing import List, Dict
import streamlit as st
from .storage import now_iso, write_json
from . import config

# Balanced starter labels across categories & priorities.
BALANCED_SEED_LABELS: List[Dict[str, str]] = [
    # Health
    {"text": "Take medicine at 8pm",                "category": "Health",            "priority": "High"},
    {"text": "Schedule dentist appointment",        "category": "Health",            "priority": "Medium"},
    {"text": "Doctor follow-up visit",              "category": "Health",            "priority": "High"},
    {"text": "Refill prescription",                 "category": "Health",            "priority": "High"},

    # Work
    {"text": "Prepare client presentation",         "category": "Work",              "priority": "High"},
    {"text": "Review pull request",                 "category": "Work",              "priority": "Medium"},
    {"text": "Plan sprint backlog",                 "category": "Work",              "priority": "Medium"},
    {"text": "Send weekly status report",           "category": "Work",              "priority": "Low"},

    # Finance
    {"text": "Pay electricity bill",                "category": "Finance",           "priority": "High"},
    {"text": "Update monthly budget",               "category": "Finance",           "priority": "Medium"},
    {"text": "File tax documents",                  "category": "Finance",           "priority": "High"},
    {"text": "Check bank statement",                "category": "Finance",           "priority": "Low"},

    # Study
    {"text": "Submit assignment",                   "category": "Study",             "priority": "High"},
    {"text": "Read lecture notes",                  "category": "Study",             "priority": "Medium"},
    {"text": "Practice math problems",              "category": "Study",             "priority": "Low"},

    # Fitness
    {"text": "Go to gym",                           "category": "Fitness",           "priority": "Medium"},
    {"text": "Morning run 5km",                     "category": "Fitness",           "priority": "Medium"},
    {"text": "Yoga session",                        "category": "Fitness",           "priority": "Low"},

    # Shopping / Errands
    {"text": "Buy groceries",                       "category": "Shopping/Errands",  "priority": "Medium"},
    {"text": "Pick up package from post office",    "category": "Shopping/Errands",  "priority": "Low"},
    {"text": "Visit pharmacy for vitamins",         "category": "Shopping/Errands",  "priority": "Medium"},

    # Travel
    {"text": "Book hotel for trip",                 "category": "Travel",            "priority": "Medium"},
    {"text": "Renew passport",                      "category": "Travel",            "priority": "High"},

    # Household
    {"text": "Clean the kitchen",                   "category": "Household",         "priority": "Medium"},
    {"text": "Do laundry",                          "category": "Household",         "priority": "Low"},
    {"text": "Fix leaky faucet",                    "category": "Household",         "priority": "High"},

    # Admin
    {"text": "Renew driver's license",              "category": "Admin",             "priority": "High"},
    {"text": "Complete registration form",          "category": "Admin",             "priority": "Medium"},

    # Personal
    {"text": "Call mom",                            "category": "Personal",          "priority": "Low"},
    {"text": "Plan birthday party",                 "category": "Personal",          "priority": "Medium"},
]

def add_seed_labels(count: int | None = None, weight: float = None) -> int:
    """Add up to `count` seed labels (deduped by text). Returns # added."""
    if weight is None:
        weight = config.SEED_WEIGHT
    items = BALANCED_SEED_LABELS if count is None else BALANCED_SEED_LABELS[:max(0, min(count, len(BALANCED_SEED_LABELS)))]
    existing_texts = {l.get("text") for l in st.session_state.labels}
    added = 0
    for it in items:
        if it["text"] in existing_texts:
            continue
        st.session_state.labels.append({
            "text": it["text"],
            "category": it["category"],
            "priority": it["priority"],
            "timestamp": now_iso(),
            "source": "seed",
            "weight": float(weight),
        })
        added += 1
    if added:
        write_json(config.LABELS_FILE, st.session_state.labels)
    return added

def auto_seed_if_needed() -> int:
    """
    Seed automatically on start if:
    - AUTO_SEED_ON_START is True AND
    - we have no labels yet, or we don't have ≥2 distinct categories or priorities.
    Never duplicates entries (dedupe by text).
    """
    if not config.AUTO_SEED_ON_START:
        return 0

    labels = st.session_state.labels or []
    cats = {l.get("category") for l in labels if l.get("category")}
    pris = {l.get("priority") for l in labels if l.get("priority")}

    if len(labels) == 0 or len(cats) < 2 or len(pris) < 2:
        return add_seed_labels(count=config.SEED_ADD_COUNT, weight=config.SEED_WEIGHT)
    return 0
