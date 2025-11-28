import duckdb
from datetime import date
from typing import List, Optional
 

# query function
def query_parquet_folder_with_filters(
    folder_glob, file_like, date_col, start_date, end_date,
    columns=None, filters=None
):
    """
    Query one or more Parquet files in a folder using DuckDB, with flexible column
    selection and optional filter conditions.

    This function is designed for programmatic / LLM tool use where:
      - The input data may be split across many Parquet files.
      - You want to target specific files by filename pattern.
      - You may request any subset of columns (or all columns).
      - You may apply arbitrary additional WHERE filters safely.

    The function:
      1) Reads schema from `folder_glob` to validate requested columns.
      2) Builds a SELECT clause dynamically from validated identifiers.
      3) Applies:
         - file selection via `filename LIKE file_like`
         - date range filter on `date_col` between `start_date` and `end_date`
         - optional extra filters from `filters`
      4) Executes the query with parameterized values to reduce injection risk.

    Parameters
    ----------
    folder_glob : str
        Glob pattern pointing to Parquet files (e.g., "database/*.parquet" or
        "/data/events_*.parquet"). DuckDB will scan all matching files.

    file_like : str
        SQL LIKE pattern matched against virtual DuckDB column `filename`
        to select only specific files (e.g., "%census%", "%2025-11%").

    date_col : str
        Name of the date / timestamp column used for the mandatory date range filter.
        Must exist in the Parquet schema.

    start_date : datetime.date | datetime.datetime | str
        Inclusive lower bound of the date range. Passed as a parameter to DuckDB.

    end_date : datetime.date | datetime.datetime | str
        Inclusive upper bound of the date range. Passed as a parameter to DuckDB.

    columns : list[str] | None, default None
        Columns to return. If None or empty, returns all columns ("*").
        All column names are validated against schema before query execution.

    filters : dict | None, default None
        Optional extra filters to be AND-ed into the WHERE clause.
        Supported forms:

        1) Equality:
           {"city": "Delhi", "status": "active"}

        2) Comparison:
           {"salary": (">", 60000), "age": (">=", 30)}

        3) IN clause:
           {"dept_id": ("IN", [10, 12, 13])}

        Notes:
        - Filter column names must exist in schema.
        - Filter values are always parameterized.

    Returns
    -------
    pandas.DataFrame
        Result of the query as a DataFrame.

    Raises
    ------
    ValueError
        If `date_col`, any `columns`, or any filter keys are not present in the schema.

    """
    
    
    con = duckdb.connect()

    schema_df = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{folder_glob}')"
    ).fetchdf()
    available_cols = set(schema_df["column_name"].tolist())

    if date_col not in available_cols:
        raise ValueError(f"{date_col} not in schema")

    if not columns:
        select_clause = "*"
    else:
        for c in columns:
            if c not in available_cols:
                raise ValueError(f"Bad column: {c}")
        select_clause = ", ".join([f'"{c}"' for c in columns])

    where_parts = ['filename LIKE ?', f'"{date_col}" BETWEEN ? AND ?']
    params = [file_like, start_date, end_date]

    if filters:
        # filters = { "col": value, "col2": (">", 5), "col3": ("IN", [1,2,3]) }
        for col, rule in filters.items():
            if col not in available_cols:
                raise ValueError(f"Bad filter column: {col}")

            if isinstance(rule, tuple):
                op, val = rule
                op = op.upper()
                if op == "IN":
                    placeholders = ", ".join(["?"] * len(val))
                    where_parts.append(f'"{col}" IN ({placeholders})')
                    params.extend(val)
                else:
                    where_parts.append(f'"{col}" {op} ?')
                    params.append(val)
            else:
                where_parts.append(f'"{col}" = ?')
                params.append(rule)

    sql = f"""
        SELECT {select_clause}
        FROM read_parquet('{folder_glob}')
        WHERE {" AND ".join(where_parts)}
    """

    return con.execute(sql, params).fetchdf()


# make query
df = query_parquet_folder_with_filters(
    "database/*.parquet",
    "%census%",
    "event_date",
    date(2025, 1, 1),
    date(2025, 1, 31),
    columns=["age", "salary", "city"],
    filters={
        "city": "Delhi",
        "salary": (">", 60000),
        "dept_id": ("IN", [10, 12, 13])
    }
)

