"""
data_agent_single.py (fixed)

Single-agent workflow:
1) Scan ./database/*.parquet to build catalog
2) LLM picks best file(s) for the query
3) LLM maps abstract fields -> real columns (synonyms)
4) Deterministic SQL execution with DuckDB
5) LLM generates insights from result
6) Save result as CSV for download

pip install langgraph duckdb pandas pyarrow typing_extensions rapidfuzz numpy
"""

from __future__ import annotations

import os, glob, json, re
import duckdb
import pandas as pd
import pyarrow.parquet as pq
import datetime as dt
from typing import TypedDict, Dict, Any, List

try:
    from typing import NotRequired
except ImportError:
    from typing_extensions import NotRequired

from langgraph.graph import StateGraph, START, END

from model_hf_api import model  # ChatHuggingFace object


# =========================================================
# 0) ChatHuggingFace wrapper
# =========================================================
def call_model(prompt: str) -> str:
    """Call ChatHuggingFace safely and return plain text."""
    if model is None:
        raise ValueError("model is None. Please initialize your ChatHuggingFace object.")
    resp = model.invoke(prompt)  # <-- IMPORTANT: invoke, not model(prompt)
    return resp.content if hasattr(resp, "content") else str(resp)


# =========================================================
# 0.1 Robust JSON extractor (all fixes)
# =========================================================
def safe_json_extract_any(text: str):
    """
    Extract JSON (dict or list) from messy LLM output.
    Handles:
      - ```json fences
      - // comments
      - trailing commas
      - extra text
      - multiple JSON blocks
    Returns parsed Python object (dict or list).
    """
    if not text:
        raise ValueError("Empty model output")

    text = text.strip()

    # fenced block
    fence = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```",
                      text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1)

    # strip // comments
    text = re.sub(r"//.*?$", "", text, flags=re.MULTILINE)

    # remove trailing commas
    text = re.sub(r",\s*([}\]])", r"\1", text)

    text = text.strip()

    # try full text
    try:
        return json.loads(text)
    except Exception:
        pass

    # brace / bracket balancing to find JSON blocks
    blocks = []
    stack = []
    start_idx = None

    for i, ch in enumerate(text):
        if ch in "{[":
            if not stack:
                start_idx = i
            stack.append(ch)
        elif ch in "}]":
            if stack:
                stack.pop()
                if not stack and start_idx is not None:
                    blocks.append(text[start_idx:i+1])
                    start_idx = None

    for chunk in reversed(blocks):
        try:
            return json.loads(chunk)
        except Exception:
            continue

    raise ValueError(f"No valid JSON found in model output:\n{text}")


# =========================================================
# make json serialisable (Timestamp → string)
# =========================================================
def json_safe(x):
    """Convert pandas/pyarrow/numpy objects to JSON-serializable Python types."""
    # pandas Timestamp / datetime / date
    if hasattr(x, "isoformat"):
        try:
            # keep only date if possible
            iso = x.isoformat()
            return iso[:10] if len(iso) >= 10 else iso
        except Exception:
            pass

    # numpy scalars
    try:
        import numpy as np
        if isinstance(x, np.generic):
            return x.item()
    except Exception:
        pass

    return x


# =========================================================
# 1) Shared state
# =========================================================
class AgentState(TypedDict):
    query: str

    catalog: NotRequired[List[Dict[str, Any]]]
    selected_sources: NotRequired[List[Dict[str, Any]]]

    abstract_fields: NotRequired[List[str]]
    column_map: NotRequired[Dict[str, str]]

    sql: NotRequired[str]
    execution_result: NotRequired[pd.DataFrame]
    exported_csv: NotRequired[str]

    insights: NotRequired[str]
    output: NotRequired[str]
    trace: NotRequired[List[Dict[str, Any]]]


def log(state: AgentState, msg: str, extra: Dict[str, Any] | None = None):
    t = state.get("trace", [])
    entry = {"ts": dt.datetime.utcnow().isoformat(), "msg": msg}
    if extra:
        entry.update(extra)
    t.append(entry)
    return t


# =========================================================
# 2) Build catalog from local parquet folder
# =========================================================
def build_catalog(folder: str = "database") -> List[Dict[str, Any]]:
    files = glob.glob(os.path.join(folder, "*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found in ./{folder}/")

    catalog = []
    for f in files:
        table_id = os.path.splitext(os.path.basename(f))[0]
        schema = pq.read_schema(f)
        columns = schema.names
        dtypes = {name: str(schema.field(name).type) for name in columns}

        # tiny sample for LLM (first 3 rows), JSON-safe
        try:
            sample_df = pq.read_table(f).to_pandas().head(3)
            sample_rows_raw = sample_df.to_dict(orient="records")
            sample_rows = [
                {k: json_safe(v) for k, v in row.items()}
                for row in sample_rows_raw
            ]
        except Exception:
            sample_rows = []

        catalog.append({
            "path": f,
            "table_id": table_id,
            "columns": columns,
            "dtypes": dtypes,
            "sample_rows": sample_rows
        })

    return catalog


# =========================================================
# 3) Deterministic helpers
# =========================================================
def fallback_match(field: str, columns: List[str]) -> str:
    """Deterministic fallback synonym match for missing LLM mappings."""
    field_l = field.lower()
    for c in columns:
        cl = c.lower()
        if field_l == cl:
            return c
        if field_l in cl:
            return c

    # fuzzy fallback
    try:
        from rapidfuzz import process, fuzz
        best, _, _ = process.extractOne(field, columns, scorer=fuzz.WRatio)
        return best
    except Exception:
        return columns[0]


def qident(name: str) -> str:
    """
    Quote SQL identifiers safely for DuckDB.
    Handles hyphens, spaces, reserved words, etc.
    """
    if name is None:
        return '""'
    # escape any embedded quotes
    safe = name.replace('"', '""')
    return f'"{safe}"'


NUMERIC_TYPES = (
    "int", "int8", "int16", "int32", "int64",
    "uint", "uint8", "uint16", "uint32", "uint64",
    "float", "float16", "float32", "float64",
    "double", "decimal"
)


def is_numeric_dtype(dtype_str: str) -> bool:
    if not dtype_str:
        return False
    d = dtype_str.lower()
    return any(t in d for t in NUMERIC_TYPES)

def looks_like_id(field_name: str) -> bool:
    f = field_name.lower()
    return any(k in f for k in ["id", "uuid", "donor", "user", "customer"])

def build_sql_for_question(
    source_path: str,
    col_map: Dict[str, str],
    plan: Dict[str, Any],
    dtypes: Dict[str, str],
) -> str:
    operation = (plan.get("operation") or "aggregate").lower()
    metric_abs = plan.get("metric", "amount")
    group_by_abs = plan.get("group_by", []) or []
    filters_abs = plan.get("filters", []) or []

    metric_col = col_map.get(metric_abs)
    if metric_col is None:
        metric_col = next(iter(col_map.values()))

    metric_dtype = dtypes.get(metric_col, "")
    metric_is_numeric = is_numeric_dtype(metric_dtype)

    metric_col_q = qident(metric_col)

    # Decide aggregation safely
    if metric_is_numeric:
        agg_expr = f"SUM({metric_col_q})"
    else:
        if metric_abs.lower() in ["count", "number", "how many", "donors"] or operation == "aggregate":
            if looks_like_id(metric_abs) or looks_like_id(metric_col):
                agg_expr = f"COUNT(DISTINCT {metric_col_q})"
            else:
                agg_expr = "COUNT(*)"
        else:
            agg_expr = "COUNT(*)"

    # group by columns
    group_by_cols = [col_map[g] for g in group_by_abs if g in col_map]
    group_by_cols_q = [qident(c) for c in group_by_cols]

    # filters
    where_clauses = []
    for f in filters_abs:
        abs_col = f.get("col")
        if not abs_col:
            continue

        real_col = col_map.get(abs_col, abs_col)
        real_col_q = qident(real_col)

        op = f.get("op", "=")
        val = f.get("value")

        if isinstance(val, list) and op.lower() == "between" and len(val) == 2:
            a, b = val
            where_clauses.append(f"{real_col_q} BETWEEN '{a}' AND '{b}'")
        else:
            where_clauses.append(f"{real_col_q} {op} '{val}'")

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    scan = f"parquet_scan('{source_path}')"

    if group_by_cols_q:
        gb = ", ".join(group_by_cols_q)
        sql = f"""
        SELECT {gb}, {agg_expr} AS value
        FROM {scan}
        {where_sql}
        GROUP BY {gb}
        ORDER BY value DESC
        """.strip()
    else:
        sql = f"""
        SELECT {agg_expr} AS value
        FROM {scan}
        {where_sql}
        """.strip()

    return sql

def execute_sql(sql: str) -> pd.DataFrame:
    con = duckdb.connect()
    return con.execute(sql).df()


def export_csv(df: pd.DataFrame, folder: str = "exports") -> str:
    os.makedirs(folder, exist_ok=True)
    ts = dt.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(folder, f"result_{ts}.csv")
    df.to_csv(path, index=False)
    return path


# =========================================================
# 4) Single Agent
# =========================================================
def data_agent(state: AgentState) -> Dict[str, Any]:
    q = state["query"]

    # ---- A) Catalog ----
    catalog = build_catalog("./database")
    trace = log(state, "Catalog built", {"num_files": len(catalog)})

    # ---- B) File picker + plan ----
    file_picker_prompt = f"""
You are a data-retrieval agent.

User question:
{q}

Available Parquet files (schema + tiny sample):
{json.dumps(catalog, indent=2)[:12000]}

Pick relevant files and a simple executable plan.

Return ONLY JSON (no markdown, no comments, no extra text):
{{
  "selected_table_ids": ["..."],
  "plan": {{
     "operation": "aggregate|breakdown",
     "metric": "amount|count|revenue|donors|...",
     "group_by": [...],
     "filters": [{{"col":"...", "op":"=", "value":"..."}}]
  }}
}}

Rules:
- "selected_table_ids" MUST be from catalog.table_id.
- If unsure, pick 1 best file.
- Plan must be simple and executable.
JSON ONLY.
""".strip()

    picker_raw = call_model(file_picker_prompt)
    picker_parsed = safe_json_extract_any(picker_raw)

    # If LLM echoed catalog (list) or wrong shape, fallback
    if not isinstance(picker_parsed, dict) or "selected_table_ids" not in picker_parsed:
        # deterministic fallback:
        selected_sources = [catalog[0]]
        plan = {
            "operation": "aggregate",
            "metric": "count",     # safe default for "how many"
            "group_by": [],
            "filters": []
        }
        trace = log(state, "LLM picker failed; using fallback",
                    {"raw_output_head": str(picker_raw)[:300]})
    else:
        selected_ids = picker_parsed.get("selected_table_ids", []) or []
        plan = picker_parsed.get("plan", {}) or {}

        selected_sources = [c for c in catalog if c["table_id"] in selected_ids]
        if not selected_sources:
            selected_sources = [catalog[0]]

    trace = log(state, "Selected sources & plan",
                {"selected_table_ids": [s["table_id"] for s in selected_sources], "plan": plan})


    selected_sources = [c for c in catalog if c["table_id"] in selected_ids]
    if not selected_sources:
        selected_sources = [catalog[0]]

    trace = log(state, "LLM selected sources & plan",
                {"selected_table_ids": [s["table_id"] for s in selected_sources], "plan": plan})

    # ---- C) Use top-1 for prototype ----
    source = selected_sources[0]
    real_cols = source["columns"]

    # ---- D) abstract_fields for schema mapping ----
    abstract_fields = list(set(
        [plan.get("metric", "amount")] +
        (plan.get("group_by", []) or []) +
        [f.get("col") for f in (plan.get("filters", []) or []) if f.get("col")]
    ))

    # ---- E) Schema mapper ----
    schema_prompt = f"""
You are a schema-mapper.

User question:
{q}

Abstract fields we need:
{abstract_fields}

Real columns (ONLY these are allowed):
{real_cols}

Real dtypes:
{source["dtypes"]}

Return ONLY a JSON object mapping each abstract field to ONE real column.
No markdown fences. No comments. No extra text.

Example:
{{
  "amount": "donation_amount",
  "vendor": "donor_name"
}}

Rules:
- Values MUST be from the real columns list.
- Do NOT invent columns.
- If unsure, choose the closest meaning.
JSON ONLY.
""".strip()

    schema_raw = call_model(schema_prompt)
    col_map = safe_json_extract_any(schema_raw)

    # ---- F) Drop hallucinated columns + fallback missing ----
    col_map = {k: v for k, v in col_map.items() if v in real_cols}

    for f in abstract_fields:
        if f not in col_map:
            col_map[f] = fallback_match(f, real_cols)

    trace = log(state, "Column mapping finalized", {"column_map": col_map})

    # ---- G) SQL + Execute ----
    sql = build_sql_for_question(source["path"], col_map, plan,source["dtypes"])
    trace = log(state, "SQL built", {"sql": sql})

    df = execute_sql(sql)
    trace = log(state, "SQL executed", {"rows": len(df), "cols": list(df.columns)})

    # ---- H) Export ----
    csv_path = export_csv(df)
    trace = log(state, "Exported CSV", {"path": csv_path})

    # ---- I) Insights ----
    preview = df.head(20).to_dict(orient="records")
    insights_prompt = f"""
You are a data analyst.

User question:
{q}

File queried:
{source["table_id"]}

Result preview:
{json.dumps(preview, indent=2)}

Explain:
1) Direct answer
2) Key patterns / insights
3) Caveats or next questions

No SQL. Keep concise.
""".strip()

    insights = call_model(insights_prompt)

    # ---- J) Final output ----
    if df.shape[0] == 1 and df.shape[1] == 1:
        val = df.iloc[0, 0]
        answer_line = f"Answer: **{val}**"
    else:
        answer_line = "Answer preview:\n\n" + df.head(20).to_markdown(index=False)

    output = f"""
{answer_line}

**Insights**
{insights}

**Download**
Your extracted data is saved here:
`{csv_path}`

(Serve `exports/` in UI for download.)
""".strip()

    trace = log(state, "Final response generated")

    return {
        "catalog": catalog,
        "selected_sources": selected_sources,
        "abstract_fields": abstract_fields,
        "column_map": col_map,
        "sql": sql,
        "execution_result": df,
        "exported_csv": csv_path,
        "insights": insights,
        "output": output,
        "trace": trace,
    }


# =========================================================
# 5) LangGraph wrapper (one node)
# =========================================================
def build_workflow():
    g = StateGraph(AgentState)
    g.add_node("data_agent", data_agent)
    g.add_edge(START, "data_agent")
    g.add_edge("data_agent", END)
    return g.compile()


if __name__ == "__main__":
    workflow = build_workflow()

    final_state = workflow.invoke({
        "query": "What is the total amount funded by donors in 2025?"
    })

    print("\n=== OUTPUT ===")
    print(final_state["output"])

    print("\n=== TRACE ===")
    for t in final_state["trace"]:
        print(t)
