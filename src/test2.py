from typing import TypedDict, Annotated
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

class Planner(TypedDict):
    start_date: Annotated[str, "Find start date"]
    end_date: Annotated[str, "Find end date"]

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0)
planner_llm = llm.with_structured_output(Planner)

result = planner_llm.invoke("What is the amount spent this year?")
print(result)