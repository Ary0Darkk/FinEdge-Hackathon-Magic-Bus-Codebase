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
import json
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
def sum_in_daterange(
    start_date: str,
    end_date: str,
):
    """Calculate the amount donated over an given date range."""
    
    csv_path="raw_data/donation_records.csv"
    date_col="donation_date"
    sum_col="donation_amount"
    
    # read csv
    df = pd.read_csv(csv_path)

    # parse date column to datetime
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    # make sure sum column is numeric
    df[sum_col] = pd.to_numeric(df[sum_col], errors="coerce")

    # filter by date range
    mask = (df[date_col] >= start_date) & (df[date_col] <= end_date)
    filtered = df.loc[mask]

    # sum (missing dates don't matter; only existing rows are summed)
    total_sum = filtered[sum_col].sum()

    return total_sum

# counts the number of donors for given date range
@tool
def count_donors_in_range(
    start_date,
    end_date,
):
    """
    Count unique donors within a specific date range.
    """
    
    csv_path = "raw_data/donation_records.csv" 
    donor_col = "donor_id"
    date_col = "donation_date"
    
    df = pd.read_csv(csv_path)

    # Parse dates safely
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    # Filter by range (inclusive)
    mask = (df[date_col] >= start_date) & (df[date_col] <= end_date)
    filtered = df.loc[mask]

    # Count unique donors (ignores NaN donors automatically)
    unique_donors = filtered[donor_col].nunique()

    return unique_donors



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
conn = sqlite3.connect(database="chatbot_1.db", check_same_thread=False)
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