# modules/ui_sections.py
import re
from typing import Set

import pandas as pd
import streamlit as st

from . import config
from .storage import reset_data, compose_due_iso, write_json, now_iso
from .ml import hybrid_classify, sort_tasks, maybe_auto_label_from_gemini


def render_sidebar():
    with st.sidebar:
        with st.expander("Settings", expanded=False):
            # Mode selector
            st.session_state.mode = st.selectbox(
                "Classification mode",
                ["Hybrid (Local first, then Gemini)", "Gemini only", "Local only"],
                index=["Hybrid (Local first, then Gemini)", "Gemini only", "Local only"].index(
                    st.session_state.mode if "mode" in st.session_state else "Hybrid (Local first, then Gemini)"
                ),
            )

            # --- NEW: Gemini API status indicator ---
            api_key = st.session_state.get("api_key", "")
            if api_key:
                st.success(f"Gemini API loaded • {config.GEMINI_MODEL}", icon="✅")
            else:
                st.warning("Gemini API not set — Gemini features disabled.", icon="⚠️")
                st.caption("Set GEMINI_API_KEY in your environment and restart the app.")

        # Local ML status (unchanged)
        cats = [x.get("category") for x in st.session_state.labels]
        pris = [x.get("priority") for x in st.session_state.labels]
        by_src = {}
        for l in st.session_state.labels:
            by_src[l.get("source", "user")] = by_src.get(l.get("source", "user"), 0) + 1

        st.markdown("**Local ML status**")
        st.write(f"- Labels: **{len(st.session_state.labels)}**  (by source: {by_src or {'user': 0}})")
        st.write(f"- Distinct categories: **{len(set([c for c in cats if c]))}** (need ≥2 for category model)")
        st.write(f"- Distinct priorities: **{len(set([p for p in pris if p]))}** (need ≥2 for priority model)")

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Clear all data"):
                reset_data()
        with c2:
            st.caption(f"Deletes {config.APP_DIR}/*.json")


def render_header():
    st.title(config.APP_TITLE)
    st.caption(
        "Local ML trains from your edits (persisted in ~/.ai_todo). "
        "Gemini optional via env key. Rules cover urgent health cases. "
        "Pseudo-labeling is on (conf≥0.80)."
    )
    st.markdown(
        """
        <style>
        .small-muted { color:#6b7280; font-size:0.9rem; }
        hr { margin: 0.5rem 0 1rem 0; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_add_task():
    st.subheader("Add a task")
    from datetime import time as _time

    colA, colB, colC = st.columns([3, 1.2, 1.2], vertical_alignment="bottom")
    with colA:
        new_text = st.text_input(
            "Describe your task", key="new_task_text", placeholder="e.g., Donate blood at 9am"
        )
    with colB:
        due_date = st.date_input("Due date (optional)", value=None)
    with colC:
        due_time = st.time_input("Time (optional)", value=_time(0, 0))

    c_add1, c_add2 = st.columns([1, 1])
    with c_add1:
        if st.button("Add", type="primary"):
            if new_text and new_text.strip():
                pred = hybrid_classify(new_text.strip(), st.session_state.mode)

                # Auto-train from Gemini if enabled & confident
                maybe_auto_label_from_gemini(new_text.strip(), pred)

                task = {
                    "id": __import__("uuid").uuid4().hex,
                    "text": new_text.strip(),
                    "category": pred["category"],
                    "priority": pred["priority"],
                    "confidence": float(pred.get("confidence", 0.6)),
                    "tags": pred.get("tags", []),
                    "created_at": now_iso(),
                    "due_date": compose_due_iso(due_date, due_time),
                    "status": "todo",
                    "model_used": pred.get("model_used", "unknown"),
                }
                st.session_state.tasks.append(task)
                write_json(config.TASKS_FILE, st.session_state.tasks)
                st.success("Task added.")
                st.rerun()
            else:
                st.warning("Please enter a task description.")
    with c_add2:
        if st.button("Mark all done"):
            for t in st.session_state.tasks:
                t["status"] = "done"
            write_json(config.TASKS_FILE, st.session_state.tasks)
            st.success("All tasks marked done.")
            st.rerun()

    # -------- Quick Trainer (manual) --------
    with st.expander("Quick Trainer (add a labeled example without creating a task)"):
        lt, lc, lp = st.columns([2, 1, 1])
        with lt:
            lt_text = st.text_input(
                "Training text", key="train_text", placeholder="e.g., Donate blood at Red Cross"
            )
        with lc:
            lt_cat = st.selectbox("Category", config.DEFAULT_CATEGORIES, index=config.DEFAULT_CATEGORIES.index("Health"))
        with lp:
            lt_pri = st.selectbox("Priority", config.PRIORITY_ORDER, index=config.PRIORITY_ORDER.index("High"))
        if st.button("Add training example"):
            if lt_text.strip():
                st.session_state.labels.append(
                    {
                        "text": lt_text.strip(),
                        "category": lt_cat,
                        "priority": lt_pri,
                        "timestamp": now_iso(),
                        "source": "user",
                        "weight": 1.0,
                    }
                )
                write_json(config.LABELS_FILE, st.session_state.labels)
                st.success("Training example added.")
            else:
                st.warning("Enter some text.")


def render_tasks_table():
    if not st.session_state.tasks:
        st.info("No tasks yet. Add your first task above.")
        return

    df = pd.DataFrame(st.session_state.tasks)

    with st.expander("Filters & search", expanded=False):
        f1, f2, f3, f4 = st.columns([1, 1.4, 1, 1.6])
        with f1:
            status_filter = st.multiselect("Status", ["todo", "done"], default=["todo", "done"])
        with f2:
            cat_filter = st.multiselect("Category", config.DEFAULT_CATEGORIES, default=config.DEFAULT_CATEGORIES)
        with f3:
            pr_filter = st.multiselect("Priority", config.PRIORITY_ORDER, default=config.PRIORITY_ORDER)
        with f4:
            search = st.text_input("Search text", placeholder="keywords...")

    mask = (
        df["status"].isin(status_filter)
        & df["category"].isin(cat_filter)
        & df["priority"].isin(pr_filter)
    )
    if search.strip():
        mask &= df["text"].str.contains(re.escape(search.strip()), case=False, na=False)

    view = sort_tasks(df[mask])
    if "selected" not in view.columns:
        view.insert(0, "selected", False)

    st.subheader("Your tasks")
    with st.form("tasks_form", clear_on_submit=False):
        edited = st.data_editor(
            view[
                [
                    "selected",
                    "id",
                    "text",
                    "category",
                    "priority",
                    "due_date",
                    "status",
                    "confidence",
                    "model_used",
                    "created_at",
                ]
            ],
            key="tasks_editor",
            num_rows="dynamic",
            hide_index=True,
            use_container_width=True,
            column_config={
                "selected": st.column_config.CheckboxColumn("Select"),
                "category": st.column_config.SelectboxColumn("Category", options=config.DEFAULT_CATEGORIES),
                "priority": st.column_config.SelectboxColumn("Priority", options=config.PRIORITY_ORDER),
                "status": st.column_config.SelectboxColumn("Status", options=["todo", "done"]),
                "due_date": st.column_config.TextColumn("Due (ISO)", help="YYYY-MM-DD or YYYY-MM-DDTHH:MM"),
                "confidence": st.column_config.NumberColumn("Conf.", format="%.2f"),
                "model_used": st.column_config.TextColumn("Model"),
                "created_at": st.column_config.TextColumn("Created"),
                "id": st.column_config.TextColumn("ID", disabled=True),
            },
        )

        cA, cB, cC, cD = st.columns([1.3, 1.6, 1.6, 1])
        save_clicked = cA.form_submit_button("Save edits")
        done_clicked = cB.form_submit_button("Mark selected ✅ Done")
        todo_clicked = cC.form_submit_button("Mark selected ⬅️ To-Do")
        del_clicked = cD.form_submit_button("🗑️ Delete selected")

    # Apply changes
    if isinstance(edited, pd.DataFrame):
        edited_map = {row["id"]: row for _, row in edited.iterrows()}
    else:
        edited_map = {}

    if save_clicked:
        changed = False
        for t in st.session_state.tasks:
            if t["id"] in edited_map:
                row = edited_map[t["id"]]
                # save label if user changed category/priority
                if t.get("category") != row["category"] or t.get("priority") != row["priority"]:
                    st.session_state.labels.append(
                        {
                            "text": row["text"],
                            "category": row["category"],
                            "priority": row["priority"],
                            "timestamp": now_iso(),
                            "source": "user",
                            "weight": 1.0,
                        }
                    )
                t["text"] = row["text"]
                t["category"] = row["category"]
                t["priority"] = row["priority"]
                t["due_date"] = row["due_date"]
                t["status"] = row["status"]
                changed = True
        if changed:
            write_json(config.TASKS_FILE, st.session_state.tasks)
            write_json(config.LABELS_FILE, st.session_state.labels)
            st.success("Changes saved.")

    selected_ids: Set[str] = (
        {row["id"] for _, row in edited.iterrows() if row.get("selected")}
        if hasattr(edited, "iterrows")
        else set()
    )

    if done_clicked:
        if selected_ids:
            for t in st.session_state.tasks:
                if t["id"] in selected_ids:
                    t["status"] = "done"
            write_json(config.TASKS_FILE, st.session_state.tasks)
            st.success(f"Marked {len(selected_ids)} as done.")
            st.rerun()
        else:
            st.info("Select at least one row.")

    if todo_clicked:
        if selected_ids:
            for t in st.session_state.tasks:
                if t["id"] in selected_ids:
                    t["status"] = "todo"
            write_json(config.TASKS_FILE, st.session_state.tasks)
            st.success(f"Moved {len(selected_ids)} back to to-do.")
            st.rerun()
        else:
            st.info("Select at least one row.")

    if del_clicked:
        if selected_ids:
            before = len(st.session_state.tasks)
            st.session_state.tasks = [t for t in st.session_state.tasks if t["id"] not in selected_ids]
            write_json(config.TASKS_FILE, st.session_state.tasks)
            st.success(f"Deleted {before - len(st.session_state.tasks)} task(s).")
            st.rerun()
        else:
            st.info("Select at least one row.")
