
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


def load_data(data_dir):
    """
    Load training and test Parquet files,
    and parse their annotation columns.
    """
    data_dir = Path(data_dir)

    train_df = pd.read_parquet(data_dir / "train.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")

    for df in (train_df, test_df):
        df["parsed_spans"] = df["spans"].apply(parse_spans)

    return train_df, test_df
