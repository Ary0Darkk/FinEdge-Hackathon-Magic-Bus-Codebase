# backend.py
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated,Literal,Optional,Sequence
from langchain_core.messages import BaseMessage, HumanMessage,SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
from dotenv import load_dotenv
from pydantic import BaseModel, Field
import sqlite3
import numpy as np
import pandas as pd
from datetime import date

load_dotenv()

# -------------------
# 1. LLM
# -------------------
def model_call():
    load_dotenv()
    
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite", temperature=0)
    
    return llm

model = model_call()    

# -------------------
# 2. Tools
# -------------------
# Tools

# amount donated in given date range
@tool
def sum_in_daterange(start_date: str, end_date: str):
    """Calculate the amount donated over a given date range."""
    csv_path="raw_data/donation_records.csv"
    date_col="donation_date"
    sum_col="donation_amount"

    df = pd.read_csv(csv_path)
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[sum_col] = pd.to_numeric(df[sum_col], errors="coerce")

    mask = (df[date_col] >= start_date) & (df[date_col] <= end_date)
    total_sum = df.loc[mask, sum_col].sum()

    # return structured output
    return {
        "tool": "sum_in_daterange",
        "start_date": start_date,
        "end_date": end_date,
        "total_sum": float(total_sum),
    }


@tool
def count_donors_in_range(start_date: str, end_date: str):
    """Return unique donors (id + name) within a specific date range."""
    csv_path = "raw_data/donation_records.csv"
    donor_id_col = "donor_id"
    date_col = "donation_date"

    df = pd.read_csv(csv_path)
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    possible_name_cols = ["donor_name", "name", "donor_full_name"]
    name_col = next((c for c in possible_name_cols if c in df.columns), None)

    mask = (df[date_col] >= start_date) & (df[date_col] <= end_date)

    cols = [donor_id_col]
    if name_col:
        cols.append(name_col)

    # ✅ copy here avoids SettingWithCopyWarning
    filtered = df.loc[mask, cols].copy()
    filtered = filtered.dropna(subset=[donor_id_col])

    unique_df = filtered.drop_duplicates(subset=[donor_id_col]).copy()

    # ✅ safe assignments on owned dataframe
    unique_df[donor_id_col] = unique_df[donor_id_col].astype(str)
    if name_col:
        unique_df[name_col] = unique_df[name_col].astype(str)

    donors = unique_df.to_dict(orient="records")

    return {
        "start_date": start_date,
        "end_date": end_date,
        "donor_name_col": name_col,
        "unique_donors": donors
    }



tools =[sum_in_daterange,count_donors_in_range]
llm_with_tools = model.bind_tools(tools)

# -------------------
# 3. State
# -------------------
class ChatState(TypedDict, total=False):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    start_date: Optional[date]
    end_date: Optional[date]
    role: Literal["user", "assistant", "system"]

# -------------------
# 4. Nodes
# -------------------
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful general-purpose assistant. "
     "Use donation tools ONLY for donation-related questions. "
     "Otherwise answer normally."),
    MessagesPlaceholder("messages"),
])

agent_runnable = prompt | llm_with_tools

def chat_node(state: ChatState):
    response = agent_runnable.invoke({"messages": state.get("messages", [])})
    return {"messages": [response]}

tool_node = ToolNode(tools)

# -------------------
# 5. Checkpointer
# -------------------
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

# -------------------
# 6. Graph
# -------------------
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")

graph.add_conditional_edges("chat_node",tools_condition)
graph.add_edge('tools', 'chat_node')

chatbot = graph.compile(checkpointer=checkpointer)

# -------------------
# 7. Helper
# -------------------
def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)