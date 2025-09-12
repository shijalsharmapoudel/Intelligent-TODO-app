# How It Works — Architecture, Models & Flow (Modular Edition)

This doc explains the code layout, data flow, and how the classifiers work — including the **pseudo‑labeling** loop.

---

## High‑Level Architecture

**UI (Streamlit)** ⇄ **Classification Pipeline** ⇄ **Storage (JSON)**

- The UI calls the pipeline when you add or edit tasks.
- The pipeline applies: **Rules → Local ML → Gemini → Keywords** (order depends on mode).
- Tasks + labels persist as JSON in `~/.ai_todo/`.

---

## What Each Module Does

- **`modules/config.py`**
  - Central place for constants:
    - Titles, storage paths (`~/.ai_todo`), categories/priorities
    - Regex rules that force **Health / High** for urgent intent (doctor, meds, *donate blood*, etc.)
    - Gemini model name and **pseudo‑labeling** toggles (`AUTO_TRAIN_FROM_GEMINI`, thresholds, weights)
- **`modules/storage.py`**
  - `init_state()` loads tasks/labels at startup and initializes session state
  - `read_json/write_json()` handle atomic JSON I/O
  - `compose_due_iso()` converts date+time widgets to ISO strings
- **`modules/ml.py`**
  - Heuristics (**keywords**) for category/priority fallback
  - Gemini client (`ensure_gemini`) and JSON‑only prompting + validation
  - Local ML:
    - TF‑IDF(1–2‑gram) → LogisticRegression for **category** and **priority** in **two heads**
    - Heads train **independently** when each has ≥2 distinct labels
    - **Sample weights**: human labels = 1.0; Gemini pseudo‑labels = 0.5
  - **Pseudo‑labeling** (`maybe_auto_label_from_gemini`):
    - Adds labels from Gemini when `confidence >= GEMINI_AUTO_TRAIN_MIN_CONF`
    - Dedupes identical `(text, category, priority)` from Gemini
  - Sorting utilities (priority→score; due date ordering)
- **`modules/ui_sections.py`**
  - `render_sidebar()` with mode select, status, and clear‑data action
  - `render_add_task()` with date/time widgets, Quick Trainer, and **Add** handler
  - `render_tasks_table()` with filters, form‑based multi‑edit, and batch actions
- **`app.py`**
  - Minimal wiring: set page config, `init_state()`, and render sections

---

## Classification Pipeline (Modes)

All modes run **Rules first** for safety. Then:

- **Hybrid (default)**: `Local ML → Gemini → Keywords`
  - If either local head is trained, predictions come from Local ML for that head; the other head may fall back to keywords.
  - If Local provides no trained head, Gemini is consulted (if key available).
- **Local only**: `Local ML → Keywords`
- **Gemini only**: `Gemini → Keywords`

The first stage to produce a valid classification wins for that task.

---

## Rules (Regex Overrides)

Deterministic patterns that force **Health / High** for urgent/medical intents, including:
- `take medicine`, `meds`, `doctor`, `hospital`, `dentist`, `appointment`
- Symptoms like `fever`, `pain`, `headache`, `prescription`
- `vaccine`, `shot`, `refill`
- **`donate blood`, `blood donation`**

Rules do **not** become training data; they’re always applied directly.

---

## Local ML (Two Independent Heads)

Each head is a tiny supervised text classifier:
- **Category**: TF‑IDF(1–2‑grams) → LogisticRegression
- **Priority**: TF‑IDF(1–2‑grams) → LogisticRegression

Training begins once a head has **≥2 distinct classes** from your labels. If only one head is trained, you’ll see e.g. `local-cat+kw-pri` in the table.

**Sample Weights & Provenance**
- Human edits & Quick Trainer examples → `source="user"`, `weight=1.0`
- Pseudo‑labels from Gemini → `source="gemini"`, `weight=0.5`
- We pass weights via `clf__sample_weight` so user labels dominate, yet the model still benefits from confident Gemini outputs.

---

## Gemini (Optional LLM)

If `GEMINI_API_KEY` is set and mode permits, we ask Gemini to return **strict JSON**:
`{category, priority, confidence, tags}`

We validate/repair JSON and fall back to keywords if needed. Gemini predictions may **feed pseudo‑labels** to Local ML (see below).

---

## Pseudo‑Labeling (Gemini → Local)

When enabled in `config.py`:
```python
AUTO_TRAIN_FROM_GEMINI = True
GEMINI_AUTO_TRAIN_MIN_CONF = 0.80
GEMINI_PSEUDOLABEL_WEIGHT = 0.5
```

Flow:
1. A task classified by **Gemini** with `confidence >= threshold` is appended to `labels.json` with `source="gemini"`, `weight=0.5`.
2. Local ML trains with **sample weights** when you next add/edit tasks (training is instantaneous for these small models).
3. Over time, Local ML begins predicting similarly to Gemini for similar texts, even **offline**.

We also dedupe identical `(text, category, priority)` pseudo‑labels to avoid spam.

---

## Examples

| Input | Mode | Output | Why |
|------|------|--------|-----|
| “Take meds at 8pm” | Any | Health / High (Rules) | Safety override |
| “Donate blood Friday 9am” | Any | Health / High (Rules) | Explicit rule |
| “Pay electricity bill” (after a few edits) | Local/Hybrid | Finance / High (Local ML) | Learned from user labels |
| “Schedule physio session next week” | Hybrid | Health / Medium (Gemini) → then Local | Gemini adds pseudo‑label; Local learns |
| “Book hotel for client summit” | Local only | Travel / Medium (Keywords) | No labels yet → heuristic |

---

## Persistence & Security

- Tasks and labels live in `~/.ai_todo/` (JSON). Copy them to back up or migrate.
- API keys are read from your environment (`GEMINI_API_KEY`) and **never shown in the UI**.
- If a key is accidentally committed or shared, rotate it.

---

## Extending

- Add new hard rules to `HEALTH_URGENT_PATTERNS` in `config.py`.
- Customize categories/keywords in `config.py`.
- Prefer Gemini first during cold‑start? Reorder the Hybrid branch in `ml.hybrid_classify`.
- Swap `LogisticRegression` for linear SVM if you want sharper margins.
- Expose a UI toggle for pseudo‑labeling in `ui_sections.render_sidebar()` if desired.
