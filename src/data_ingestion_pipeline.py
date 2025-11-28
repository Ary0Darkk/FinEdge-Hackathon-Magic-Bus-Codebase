import pandas as pd
import os

# format detection
def detect_format(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    formats = {
        ".csv": "csv",
        ".xlsx": "excel",
        ".xls": "excel",
        ".json": "json",
        ".xml": "xml",
        ".tsv": "csv",
        ".parquet": "parquet",
    }
    return formats.get(ext, "unknown")

# unified loader
def load_file(path, fmt):
    if fmt == "csv":
        return pd.read_csv(path)
    if fmt == "excel":
        return pd.read_excel(path)
    if fmt == "json":
        return pd.read_json(path)
    if fmt == "xml":
        return pd.read_xml(path)
    if fmt == "parquet":
        return pd.read_parquet(path)

    raise ValueError(f"Unsupported format: {fmt}")

# normalise
def normalize(df):
    # Strip column names
    df.columns = [str(c).strip().replace(" ", "_") for c in df.columns]

    # Fix data types automatically
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="ignore")
        df[col] = pd.to_datetime(df[col], errors="ignore")

    return df


# convert to paraquet
def write_parquet(df, output_path):
    df.to_parquet(output_path, engine="pyarrow", index=False)


# pipeline 
def convert_to_parquet(input_path, output_path):
    fmt = detect_format(input_path)
    df = load_file(input_path, fmt)
    df = normalize(df)
    write_parquet(df, output_path)
    return output_path


convert_to_parquet("raw_data/donation_records.csv", "database/donation_records.parquet")