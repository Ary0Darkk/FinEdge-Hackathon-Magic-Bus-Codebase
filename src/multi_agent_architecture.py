from langgraph.graph import StateGraph, START, END
from typing import TypedDict,Annotated,Optional,Literal
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import StructuredTool, tool
from dotenv import load_dotenv
from pydantic import BaseModel,Field
import pandas as pd
import os
import duckdb

# model call
def model_call():
    load_dotenv()
    
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite", temperature=0)
    
    return llm


# model = model_call()
# result = model.invoke("Who is Dhoni?")
# print(result)

# structured model
class planner(BaseModel):
    start_date:str=Field(description="Find the start date")
    end_date:str=Field(description="Find the end date")
    role:Literal['donor','reciever'] = Field(description="Role of person")
  
model = model_call()    
# date_model = model.with_structured_output(planner)


# result = date_model.invoke("What is amount spent from 2 June to 3 March of 2024?")

# print(result)

# data extraction
# def list_csv_columns(csv_path:str, **read_csv_kwargs):
#     """
#     Returns a list of column names in the CSV.
    
#     csv_path: path to CSV file
#     read_csv_kwargs: optional args for pd.read_csv (sep, encoding, etc.)
#     """
#     df = pd.read_csv(csv_path, nrows=0, **read_csv_kwargs)  # reads only header
#     return df.columns.tolist()


# # Example:
# cols = list_csv_columns("raw_data/donation_records.csv")
# print(cols)


# sum of amount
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

# amount_sum = StructuredTool.from_function(
#     func=sum_in_daterange,
#     name="sum_amount",
#     description="finds sum of amount donated by donors in specific date range",
#     args_schema=planner
# )

# model_with_tool = model.bind_tools([sum_in_daterange])

# result = model_with_tool.invoke('What is amount spent from 2 March to 3 June of 2024?').tool_calls[0]
# print(result)

# ans = sum_in_daterange.invoke(result)
# print(ans)

# Example usage
# total = sum_in_daterange_csv(
#     csv_path="raw_data/donation_records.csv",
#     date_col="donation_date",
#     sum_col="donation_amount",
#     start_date="2024-01-01",
#     end_date="2024-12-31"
# )

# print("Total sum:", total)

# count of donors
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

model_with_tool = model.bind_tools([sum_in_daterange,count_donors_in_range])

result = model_with_tool.invoke('calculate count of donors and amount donated from 2 March to 3 June of 2024').tool_calls
print(result)

# ans = count_donors_in_range.invoke(result)
# print(ans)



# Example usage:
# donor_count = count_donors_in_range(
#     csv_path="raw_data/donation_records.csv",
#     donor_col="donor_id",
#     date_col="donation_date",
#     start_date="2024-01-01",
#     end_date="2024-12-31"
# )

# print("Unique donors in range:", donor_count)




















# # create state class
# class agentState(TypedDict):
#     query: str
#     fy_range: Required[str]
#     candidate_sources: Required[List[Dict[str, Any]]]
#     selected_source: Required[Dict[str, Any]]
#     column_map: Required[Dict[str, str]]
#     query_plan: Required[Dict[str, Any]]
#     execution_result: Required[Any]
#     output: Required[str]
#     trace: Required[List[Dict[str, Any]]]


# def planner(state:agentState):
    
#     # prompt
#     query = state["query"]
    
#     # form a prompt
#     prompt = f'Make a plan for given task to execute with other sub-agents: {query}'
    
#     # invoke model
#     model.invoke(prompt)
    
#     return agentState
    
# # catalog retrieval
# def catalog_retreival_agent(state:agentState):
#     return 


    
# # create graph
# graph = StateGraph(agentState)

# # add nodes
# graph.add_node("planner_agent",planner)
# graph.add_node("catalog_retreival_agent",catalog_retreival_agent)
# graph.add_node("context_evaluator_agent",context_evaluator_agent)
# graph.add_node("schema_mapper_agent",schema_mapper_agent)
# graph.add_node("plan_finaliser_agent",plan_finaliser_agent)
# graph.add_node("execution_agent",execution_agent)
# graph.add_node("gpa_evaluator_agent",gpa_evaluator_agent)
# graph.add_node("exporter_agent",exporter_agent)



# # make edges
# graph.add_edge(START,"planner_agent")
# graph.add_edge("planner_agent","catalog_retreival_agent")
# graph.add_edge("catalog_retreival_agent","context_evaluator_agent")
# graph.add_edge("context_evaluator_agent","schema_mapper_agent")
# graph.add_edge("schema_mapper_agent","plan_finaliser_agent")
# graph.add_edge("plan_finaliser_agent","execution_agent")
# graph.add_edge("execution_agent","gpa_evaluator_agent")
# graph.add_edge("gpa_evaluator_agent","exporter_agent")
# graph.add_edge("exporter_agent",END)



# # compile graph
# workflow = graph.compile()


# # execute
# # initial_state = {
# #     'query':'How far moon is from earth?'
# # }

# # final_state = workflow.invoke(initial_state)

# # print(final_state['output'])