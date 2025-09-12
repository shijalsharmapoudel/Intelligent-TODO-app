import json, os
from datetime import datetime, date, time
from typing import Any, Optional

import streamlit as st
from . import config

def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")

def read_json(path: str, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default
    except Exception as e:
        st.warning(f"Could not read {path}: {e}")
        return default

def write_json(path: str, data) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)

def init_state():
    if "api_key" not in st.session_state:
        st.session_state.api_key = config.DEFAULT_GEMINI_API_KEY
    if "mode" not in st.session_state:
        st.session_state.mode = "Hybrid (Local first, then Gemini)"
    if "tasks" not in st.session_state:
        st.session_state.tasks = read_json(config.TASKS_FILE, [])
    if "labels" not in st.session_state:
        st.session_state.labels = read_json(config.LABELS_FILE, [])

def reset_data():
    st.session_state.tasks = []
    st.session_state.labels = []
    write_json(config.TASKS_FILE, [])
    write_json(config.LABELS_FILE, [])
    st.success("Cleared tasks & labels.")
    st.rerun()

def compose_due_iso(d: Optional[date], t: Optional[time]) -> str:
    if not d: return ""
    t = t or time(0,0)
    return datetime.combine(d, t).isoformat(timespec="minutes")