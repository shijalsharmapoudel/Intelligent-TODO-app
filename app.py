# Entry point
import streamlit as st

from modules import config
from modules.storage import init_state
from modules.ui_sections import render_sidebar, render_header, render_add_task, render_tasks_table
from modules import seeds  # NEW

st.set_page_config(page_title=config.APP_TITLE, page_icon="✅", layout="wide")

# Load session & data
init_state()

# Auto-seed on first run / low-diversity label sets
try:
    added = seeds.auto_seed_if_needed()
    if added:
        # subtle hint; not intrusive
        st.toast(f"Pre-trained with {added} starter labels.", icon="✅")
except Exception:
    # never block the app if seeding fails
    pass

render_header()
render_sidebar()
render_add_task()
render_tasks_table()
