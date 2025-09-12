# AI-Powered To‑Do (ML‑ish) — Modular Edition

A clean, fast **Streamlit** app that classifies your tasks using:
- **Rules** (regex) for safety — urgent health intent is always caught
- **Local ML** (TF‑IDF + Logistic Regression) that *learns from your edits*
- **Gemini** *(optional)* for nuanced language cases
- **Keywords** fallback so nothing ever breaks
- **Pseudo‑labeling** — Local ML can **learn from high‑confidence Gemini outputs** automatically

> **No API key UI.** If you want Gemini, set `GEMINI_API_KEY` as an environment variable.  
> **Data persists** to `~/.ai_todo/` (`tasks.json`, `labels.json`).


## Project Structure

```
ai_todo_modular/
├─ app.py                      # Entry point (tiny, wires sections together)
├─ modules/
│  ├─ __init__.py
│  ├─ config.py                # Constants, paths, categories, regex rules, Gemini model name,
│  │                           # and pseudo‑labeling toggles (confidence threshold, weights)
│  ├─ storage.py               # Persistence helpers (read/write JSON), session init, utilities
│  ├─ ml.py                    # Heuristics, Gemini client, local ML, pseudo‑labeling, sorting
│  └─ ui_sections.py           # Sidebar, header, "Add task" form, tasks table & batch actions
├─ requirements.txt
└─ .gitignore
```

### What each file does (quick version)
- **`app.py`**: minimal bootstrap; calls UI section functions.
- **`modules/config.py`**: the **single place** to tweak categories, regex rules, paths, Gemini model name, and **pseudo‑labeling** behavior:
  - `AUTO_TRAIN_FROM_GEMINI` (True/False)
  - `GEMINI_AUTO_TRAIN_MIN_CONF` (default 0.80)
  - `GEMINI_PSEUDOLABEL_WEIGHT` (default 0.5)
- **`modules/storage.py`**: persistent storage in `~/.ai_todo/`, Streamlit session state setup, and date/time helpers.
- **`modules/ml.py`**: classification logic:
  - **Rules** → **Local ML** (partial heads + sample weights) → **Gemini** → **Keywords** fallback
  - Pseudo‑labeling (`maybe_auto_label_from_gemini`) adds high‑confidence Gemini outputs to labels with lower weight.
- **`modules/ui_sections.py`**: declarative UI broken into small functions; form‑based edits so you can change multiple fields and save at once.

---

## Quick Start

```bash
# 1) Create & activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 2) Install deps
pip install -r requirements.txt

# 3) Run
streamlit run app.py
```

Open the local URL Streamlit prints (usually http://localhost:8501).

Your data is saved to:
```
~/.ai_todo/tasks.json
~/.ai_todo/labels.json
```


## (Optional) Enable Gemini

Set your key **in your shell** *before* launching the app:

**macOS / Linux**
```bash
export GEMINI_API_KEY="AIza...your_key..."
streamlit run app.py
```

**Windows (PowerShell)**
```powershell
setx GEMINI_API_KEY "AIza...your_key..."
# open a new terminal, then:
streamlit run app.py
```

> The app **does not** show or store your key in the UI; it only reads `GEMINI_API_KEY` from your environment.


## Using the App

### Add Tasks
- Enter task text; optionally pick **Due date** and **Time**; click **Add**.

### Edit Tasks
- Use the table to change **Text / Category / Priority / Status / Due**.
- Click **Save edits**. Your corrections are saved to `labels.json` and train Local ML.

### Batch Actions
- Tick **Select** for one or more rows, then click:
  - **Mark selected ✅ Done**
  - **Mark selected ⬅️ To‑Do**
  - **🗑️ Delete selected**

### Filters & Search
- Expand **Filters & search** to filter by Status, Category, Priority, and search keywords.

### Quick Trainer (optional)
- Add labeled examples **without** creating real tasks. Helpful when bootstrapping the local model.


## Modes & Precedence

- **Hybrid (default)**: `Rules → Local ML → Gemini → Keywords`
- **Local only**: `Rules → Local ML → Keywords`
- **Gemini only**: `Rules → Gemini → Keywords`

Select the mode in **Sidebar → Settings**.


## Pseudo‑labeling (Gemini → Local ML)

When **Hybrid/Gemini** mode is active, the app can **auto‑learn** from Gemini predictions:

- Controlled in `modules/config.py`:
  ```python
  AUTO_TRAIN_FROM_GEMINI = True        # turn off by setting to False
  GEMINI_AUTO_TRAIN_MIN_CONF = 0.80    # only learn if Gemini confidence >= 0.80
  GEMINI_PSEUDOLABEL_WEIGHT = 0.5      # weaker than human labels (1.0)
  ```
- High‑confidence Gemini outputs are appended to `labels.json` with
  ```json
  {"source":"gemini","weight":0.5}
  ```
- Human edits and Quick Trainer examples are saved with
  ```json
  {"source":"user","weight":1.0}
  ```
- Training uses **sample weights** so your edits dominate while still learning from Gemini.

You can see total label counts and breakdown by source in the sidebar under **Local ML status**.


## Troubleshooting

- **Seeing `model_used = keywords`**  
  You need more/diverse labels. Local ML trains **category** and **priority** heads **independently**; you’ll see `local-cat+kw-pri` or `kw-cat+local-pri` until both have ≥2 distinct classes.
- **Gemini isn’t used**  
  Ensure `GEMINI_API_KEY` is set in your **environment** and you’re in **Hybrid** or **Gemini only** mode.
- **Disable pseudo‑labeling**  
  Set `AUTO_TRAIN_FROM_GEMINI = False` in `modules/config.py`.


## Security Notes

- Keep your API key **out of source control**. Don’t hard‑code it.
- If a key was committed or shared, rotate it in your provider’s console.


## Credits

Built by Aayush. Designed to be fast, simple, and easy to extend.
