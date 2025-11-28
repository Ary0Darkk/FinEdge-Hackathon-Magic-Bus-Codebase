import streamlit as st
from backend import chatbot, retrieve_all_threads
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import uuid
import json
import pandas as pd
from datetime import datetime
import numpy as np


# =========================== Utilities ===========================
def generate_thread_id():
    return uuid.uuid4()

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []
    st.session_state["tool_outputs"] = []
    st.session_state["pending_tool_calls"] = {}

def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)

def load_conversation(thread_id):
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    return state.values.get("messages", [])


# ======================= Session Initialization ===================
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "tool_outputs" not in st.session_state:
    st.session_state["tool_outputs"] = []   # final merged tool outputs

if "pending_tool_calls" not in st.session_state:
    st.session_state["pending_tool_calls"] = {}  # tool_call_id -> args

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

add_thread(st.session_state["thread_id"])


# ============================ Sidebar ============================
st.sidebar.title("Magic Bus AI")
st.sidebar.image("ui_st\magic_bus_logo.jpg",width=130)

if st.sidebar.button("New Chat"):
    reset_chat()

st.sidebar.header("My Conversations")
for thread_id in st.session_state["chat_threads"][::-1]:
    if st.sidebar.button(str(thread_id)):
        st.session_state["thread_id"] = thread_id
        messages = load_conversation(thread_id)

        temp_messages = []
        for msg in messages:
            role = "user" if isinstance(msg, HumanMessage) else "assistant"
            temp_messages.append({"role": role, "content": msg.content})
        st.session_state["message_history"] = temp_messages


# ============================ Main UI ============================

# Render history
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.text(message["content"])

user_input = st.chat_input("Type here")

if user_input:
    # Show user's message
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.text(user_input)

    CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {"thread_id": st.session_state["thread_id"]},
        "run_name": "chat_turn",
    }

    # Assistant streaming block
    with st.chat_message("assistant"):
        status_holder = {"box": None}

        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                # 1) Capture tool call args from AIMessage
                if isinstance(message_chunk, AIMessage) and getattr(message_chunk, "tool_calls", None):
                    for tc in message_chunk.tool_calls:
                        tc_id = tc.get("id")
                        if tc_id:
                            st.session_state["pending_tool_calls"][tc_id] = {
                                "tool": tc.get("name"),
                                "args": tc.get("args", {}),
                            }

                # 2) Capture tool results from ToolMessage
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    tc_id = getattr(message_chunk, "tool_call_id", None)

                    pending = st.session_state["pending_tool_calls"].pop(tc_id, {}) if tc_id else {}
                    args = pending.get("args", {})

                    st.session_state["tool_outputs"].append({
                        "thread_id": str(st.session_state["thread_id"]),
                        "tool": tool_name,
                        "start_date": args.get("start_date"),
                        "end_date": args.get("end_date"),
                        "result": message_chunk.content,
                    })

                    # status UI
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"🔧 Using `{tool_name}` …", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"🔧 Using `{tool_name}` …",
                            state="running",
                            expanded=True,
                        )

                # Stream only assistant tokens
                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="✅ Tool finished", state="complete", expanded=False
            )

    # Save assistant message
    st.session_state["message_history"].append(
        {"role": "assistant", "content": ai_message}
    )


# ====================== Download Section (AFTER streaming) ======================

def export_unique_donors_csv():
    donors = []

    for item in st.session_state["tool_outputs"]:
        res = item.get("result")

        # if tool returned dict with unique_donors
        if isinstance(res, dict) and "unique_donors" in res:
            donors.extend(res["unique_donors"])

    if not donors:
        return None

    # global unique by donor_id across turns
    df = pd.DataFrame(donors).drop_duplicates(subset=["donor_id"])

    return df.to_csv(index=False).encode("utf-8")

csv_bytes = export_unique_donors_csv()
if csv_bytes:
    st.sidebar.download_button(
        "Download unique donors (CSV)",
        data=csv_bytes,
        file_name="unique_donors.csv",
        mime="text/csv",
    )
else:
    st.sidebar.info("Run a donation query to enable download.")
