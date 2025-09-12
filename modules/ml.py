# modules/ml.py
import json, re
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

# Optional sklearn
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
except Exception:
    TfidfVectorizer = None
    LogisticRegression = None
    Pipeline = None

from . import config
from .storage import write_json, now_iso

genai = None  # lazy-loaded module


# -------- Heuristics --------
def keyword_category(task: str) -> str:
    t = task.lower()
    for pat, cat in config.KEYWORD_CATEGORY_RULES:
        if re.search(pat, t):
            return cat
    return "Personal" if re.search(r"\bfamily|friend|birthday|party\b", t) else "Other"

def keyword_priority(task: str) -> str:
    t = task.lower()
    if any(re.search(p, t) for p in config.HEALTH_URGENT_PATTERNS): return "High"
    if re.search(r"\bASAP|urgent|immediately|today|now\b", t, flags=re.IGNORECASE): return "High"
    if re.search(r"\btomorrow|this week|soon\b", t): return "Medium"
    return "Medium"


# -------- Gemini --------
def ensure_gemini():
    global genai
    if genai is not None:
        return genai
    if not st.session_state.get("api_key"):
        return None
    try:
        import google.generativeai as genai_lib
        genai_lib.configure(api_key=st.session_state.api_key)
        genai = genai_lib
        return genai
    except Exception as e:
        st.warning(f"Gemini not available: {e}")
        return None

def _safe_json_loads(s: str):
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"(\{.*\}|\[.*\])", s, flags=re.S)
        if m:
            try:
                return json.loads(m.group(1))
            except Exception:
                return None
    return None

def classify_with_gemini(task: str) -> Optional[Dict[str, Any]]:
    gen = ensure_gemini()
    if not gen:
        return None
    try:
        model = gen.GenerativeModel(config.GEMINI_MODEL)
        system = (
            "Respond ONLY with JSON for the given to-do. "
            f"Fields: category ({', '.join(config.DEFAULT_CATEGORIES)}), "
            "priority (Low|Medium|High), confidence (0..1), tags (array). "
            "If medicine/doctor/hospital/symptoms/blood donation → category=Health and often priority=High."
        )
        resp = model.generate_content([system, f"Task: {task}"],
                                      generation_config={"response_mime_type": "application/json"})
        txt = (getattr(resp, "text", None) or "").strip()
        data = _safe_json_loads(txt)
        if isinstance(data, list) and data and isinstance(data[0], dict):
            data = data[0]
        if not isinstance(data, dict):
            raise ValueError("Model returned non-dict JSON.")
        cat, pr = data.get("category"), data.get("priority")
        if cat not in config.DEFAULT_CATEGORIES: data["category"] = keyword_category(task)
        if pr not in config.PRIORITY_ORDER:     data["priority"] = keyword_priority(task)
        if "confidence" not in data or not isinstance(data["confidence"], (int,float)): data["confidence"]=0.7
        if "tags" not in data or not isinstance(data["tags"], list): data["tags"]=[]
        data["model_used"] = config.GEMINI_MODEL
        return data
    except Exception as e:
        st.info(f"Gemini classification fallback due to: {e}")
        return None


# -------- Local ML --------
def get_local_models(labels: List[Dict[str, Any]]):
    """Train category and priority independently if enough diversity, with sample weights."""
    cat_clf = None
    pri_clf = None
    if Pipeline and labels:
        texts = [x["text"] for x in labels]
        cats  = [x["category"] for x in labels]
        pris  = [x["priority"] for x in labels]
        wts   = [float(x.get("weight", 1.0)) for x in labels]

        if len(set(cats)) >= 2:
            cat_clf = Pipeline([
                ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=1)),
                ("clf", LogisticRegression(max_iter=1000))
            ])
            cat_clf.fit(texts, cats, clf__sample_weight=wts)

        if len(set(pris)) >= 2:
            pri_clf = Pipeline([
                ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=1)),
                ("clf", LogisticRegression(max_iter=1000))
            ])
            pri_clf.fit(texts, pris, clf__sample_weight=wts)
    return cat_clf, pri_clf


def _predict_with_conf(model, text):
    """
    Returns (label, confidence, source):
      - source is 'local' if a model was used, 'kw' if caller provided keyword fallback.
    If model has predict_proba, we return max class prob; else 0.60 as a heuristic.
    """
    if model is None:
        return None, 0.0, "kw"
    try:
        proba = model.predict_proba([text])[0]
        classes = model.classes_
        idx = int(proba.argmax())
        label = classes[idx]
        conf = float(proba[idx])
        return label, conf, "local"
    except Exception:
        label = model.predict([text])[0]
        return label, 0.60, "local"


def classify_local(task: str, cat_clf, pri_clf) -> Dict[str, Any]:
    """
    Use trained heads (with real probabilities) and fall back to keywords when local is unsure.
    Confidence = average of per-head confidences actually used.
    """
    used = []

    # keyword baselines for disagreement checks
    kw_cat = keyword_category(task)
    kw_pri = keyword_priority(task)

    # --- Category ---
    cat_label, cat_conf, cat_src = _predict_with_conf(cat_clf, task)
    if cat_src == "local":
        if (getattr(config, "KEYWORD_OVERRIDE_ON_DISAGREEMENT", True)
            and cat_conf < getattr(config, "LOCAL_CONF_THRESHOLD", 0.55)
            and kw_cat != cat_label):
            category = kw_cat
            used.append("local-cat→kw")
            cat_conf_used = 0.55
        else:
            category = cat_label
            used.append("local-cat")
            cat_conf_used = cat_conf
    else:
        category = kw_cat
        used.append("kw-cat")
        cat_conf_used = 0.55

    # --- Priority ---
    pri_label, pri_conf, pri_src = _predict_with_conf(pri_clf, task)
    if pri_src == "local":
        if (getattr(config, "KEYWORD_OVERRIDE_ON_DISAGREEMENT", True)
            and pri_conf < getattr(config, "LOCAL_CONF_THRESHOLD", 0.55)
            and kw_pri != pri_label):
            priority = kw_pri
            used.append("local-pri→kw")
            pri_conf_used = 0.55
        else:
            priority = pri_label
            used.append("local-pri")
            pri_conf_used = pri_conf
    else:
        priority = kw_pri
        used.append("kw-pri")
        pri_conf_used = 0.55

    overall_conf = round((cat_conf_used + pri_conf_used) / 2.0, 2)

    return {
        "category": category,
        "priority": priority,
        "confidence": overall_conf,
        "conf_cat": round(cat_conf_used, 2),
        "conf_pri": round(pri_conf_used, 2),
        "tags": [],
        "model_used": "+".join(used),
    }


# -------- Pseudo-labeling (Gemini -> Local) --------
def maybe_auto_label_from_gemini(task_text: str, pred: Dict[str, Any]) -> None:
    if not config.AUTO_TRAIN_FROM_GEMINI:
        return
    if pred.get("model_used") != config.GEMINI_MODEL:
        return
    conf = float(pred.get("confidence", 0.0) or 0.0)
    if conf < config.GEMINI_AUTO_TRAIN_MIN_CONF:
        return

    # dedupe exact same (text, category, priority) from gemini
    for l in reversed(st.session_state.labels):
        if l.get("source") == "gemini" and l.get("text") == task_text \
           and l.get("category") == pred["category"] and l.get("priority") == pred["priority"]:
            return

    st.session_state.labels.append({
        "text": task_text,
        "category": pred["category"],
        "priority": pred["priority"],
        "timestamp": now_iso(),
        "source": "gemini",
        "weight": config.GEMINI_PSEUDOLABEL_WEIGHT
    })
    write_json(config.LABELS_FILE, st.session_state.labels)


# -------- Router --------
def hybrid_classify(task: str, mode: str) -> Dict[str, Any]:
    # 1) rules first (override)
    if any(re.search(p, task.lower()) for p in config.HEALTH_URGENT_PATTERNS):
        return {"category":"Health","priority":"High","confidence":0.9,"tags":["health"],"model_used":"rules"}

    cat_clf, pri_clf = get_local_models(st.session_state.labels)

    def fallback_keywords():
        return {"category":keyword_category(task), "priority":keyword_priority(task),
                "confidence":0.5, "tags":[], "model_used":"keywords"}

    if mode.startswith("Hybrid"):
        # Local prediction (with per-head probabilities & keyword rescue)
        local_pred = classify_local(task, cat_clf, pri_clf)
        used = local_pred["model_used"]
        overall_conf = float(local_pred.get("confidence", 0.0) or 0.0)

        # ---- Background Gemini learning when Local is weak (no UI change) ----
        try:
            trigger_bg = (
                getattr(config, "BG_GEMINI_LEARN_WHEN_LOCAL_UNSURE", True)
                and (
                    overall_conf < getattr(config, "BG_GEMINI_TRIGGER_CONF", 0.65)
                    or "→kw" in used                       # keyword rescue happened
                    or "(maj)" in used                      # if majority-fallback is enabled
                )
            )
            if trigger_bg:
                g_bg = classify_with_gemini(task)
                if g_bg:
                    maybe_auto_label_from_gemini(task, g_bg)  # teach Local silently
                    local_pred["model_used"] += "+bg-gemini"
        except Exception:
            pass  # never block the app

        # ---- NEW: Let Gemini be the FINAL answer when Local looks weak ----
        should_switch = (
            getattr(config, "USE_GEMINI_FOR_FINAL_PRED_WHEN_LOCAL_UNSURE", True)
            and overall_conf < getattr(config, "FINAL_PRED_TRIGGER_CONF", 0.55)
        )
        if should_switch:
            g = classify_with_gemini(task)
            if g and float(g.get("confidence", 0.0) or 0.0) >= getattr(config, "FINAL_PRED_MIN_GEMINI_CONF", 0.70):
                # learn from it too
                maybe_auto_label_from_gemini(task, g)
                g["model_used"] += "+overruled-local"
                return g

        # Otherwise: keep Local/Keyword result
        return local_pred

    elif mode == "Gemini only":
        return classify_with_gemini(task) or fallback_keywords()

    else:  # Local only
        return classify_local(task, cat_clf, pri_clf)


# -------- Sorting --------
def priority_to_score(p: str) -> int:
    return {"Low":1, "Medium":2, "High":3}.get(p, 2)

def sort_tasks(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["priority_score"] = df["priority"].map(priority_to_score) if "priority" in df.columns else 2
    def due_to_dt(x):
        from datetime import datetime
        try: return datetime.fromisoformat(x) if isinstance(x, str) and x else None
        except Exception: return None
    df["due_dt"] = df["due_date"].apply(due_to_dt) if "due_date" in df.columns else None
    df = df.sort_values(by=["status","priority_score","due_dt"], ascending=[True,False,True], kind="mergesort")
    return df.drop(columns=["priority_score"], errors="ignore")
