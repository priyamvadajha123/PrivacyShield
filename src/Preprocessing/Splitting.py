
from sklearn.model_selection import GroupShuffleSplit


def split_train_validation(
    df,
    test_size=0.20,
    random_state=42,
    group_column="uid"
):
    """
    Create a reproducible group-aware train/validation split.

    Records sharing the same UID remain in the same split.

    Args:
        df: Input training DataFrame.
        test_size: Validation proportion.
        random_state: Fixed random seed.
        group_column: Column used for grouping.

    Returns:
        train_df, val_df
    """

    if group_column not in df.columns:
        raise ValueError(
            f"Grouping column '{group_column}' not found."
        )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state
    )

    train_idx, val_idx = next(
        splitter.split(
            df,
            groups=df[group_column]
        )
    )

    train_split = df.iloc[train_idx].copy().reset_index(drop=True)
    val_split = df.iloc[val_idx].copy().reset_index(drop=True)

    # Check UID-level isolation
    shared_groups = (
        set(train_split[group_column])
        & set(val_split[group_column])
    )

    if shared_groups:
        raise ValueError(
            f"Data leakage detected: {len(shared_groups)} "
            "groups appear in both splits."
        )

    return train_split, val_split
