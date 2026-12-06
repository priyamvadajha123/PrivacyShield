
from pathlib import Path
import ast
import pandas as pd


def parse_spans(value):
    """
    Parse serialized PII annotations into a list of dictionaries.
    """
    if isinstance(value, list):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError, TypeError,
                MemoryError, RecursionError) as exc:
            raise ValueError("Unable to parse span annotations") from exc
    else:
        raise TypeError(f"Unsupported spans type: {type(value)}")

    if not isinstance(parsed, list):
        raise ValueError("Expected spans to contain a list")

    return parsed


def load_partition(data_dir, partition, *, columns=None):
    """Load one partition, optionally projecting columns to reduce memory use."""
    if partition not in {"train", "test"}:
        raise ValueError("Expected train or test partition")
    df = pd.read_parquet(Path(data_dir) / f"{partition}.parquet", columns=None if columns is None else list(columns))
    if "spans" in df:
        df["parsed_spans"] = df["spans"].apply(parse_spans)
    return df


def load_data(data_dir):
    """Load both source partitions for existing preprocessing callers."""
    return load_partition(data_dir, "train"), load_partition(data_dir, "test")
