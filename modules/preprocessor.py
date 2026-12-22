import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from typing import List, Tuple, Dict, Any


def apply_label_encoding(
    df: pd.DataFrame,
    columns: List[str],
    drop_original: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, int]]]:
    """
    Apply Label Encoding to selected categorical columns.
    Returns (updated_df, mappings_dict) where mappings_dict shows category -> integer code.
    """
    df_out = df.copy()
    mappings: Dict[str, Dict[str, int]] = {}

    for col in columns:
        if col not in df_out.columns:
            continue
        le = LabelEncoder()
        series = df_out[col].astype("object")
        non_null_mask = series.notna()
        if non_null_mask.sum() == 0:
            continue

        encoded_vals = le.fit_transform(series[non_null_mask].astype(str))
        new_col = col if drop_original else f"{col}_encoded"
        df_out[new_col] = np.nan
        df_out.loc[non_null_mask, new_col] = encoded_vals
        df_out[new_col] = df_out[new_col].astype("Int64")

        mappings[col] = {str(cls): int(idx) for idx, cls in enumerate(le.classes_)}

    return df_out, mappings


def apply_one_hot_encoding(
    df: pd.DataFrame,
    columns: List[str],
    drop_first: bool = False,
    max_unique: int = 30,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Apply One-Hot Encoding to selected categorical columns.
    Skips columns whose unique count exceeds max_unique to prevent column explosion.
    Returns (updated_df, skipped_columns).
    """
    df_out = df.copy()
    valid_cols: List[str] = []
    skipped_cols: List[str] = []

    for col in columns:
        if col not in df_out.columns:
            continue
        if df_out[col].nunique(dropna=True) > max_unique:
            skipped_cols.append(col)
        else:
            valid_cols.append(col)

    if valid_cols:
        df_out = pd.get_dummies(
            df_out,
            columns=valid_cols,
            drop_first=drop_first,
            dtype=int,
        )

    return df_out, skipped_cols


def apply_scaling(
    df: pd.DataFrame,
    columns: List[str],
    method: str = "standard",
    replace_original: bool = False,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Scale selected numeric columns using StandardScaler or MinMaxScaler.
    method: 'standard' or 'minmax'
    Returns (updated_df, scaled_columns).
    """
    df_out = df.copy()
    scaler = StandardScaler() if method == "standard" else MinMaxScaler()
    suffix = "std" if method == "standard" else "minmax"
    scaled_cols: List[str] = []

    for col in columns:
        if col not in df_out.columns or not pd.api.types.is_numeric_dtype(df_out[col]):
            continue
        non_null_mask = df_out[col].notna()
        if non_null_mask.sum() < 2:
            continue

        values = df_out.loc[non_null_mask, [col]].astype(float)
        transformed = scaler.fit_transform(values).ravel()

        target_col = col if replace_original else f"{col}_{suffix}"
        df_out[target_col] = np.nan
        df_out.loc[non_null_mask, target_col] = np.round(transformed, 4)
        scaled_cols.append(target_col)

    return df_out, scaled_cols


def get_preprocessing_preview(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
) -> Dict[str, Any]:
    """Return a concise before/after shape and column comparison."""
    added_cols = [c for c in df_after.columns if c not in df_before.columns]
    removed_cols = [c for c in df_before.columns if c not in df_after.columns]
    return {
        "rows_before": df_before.shape[0],
        "rows_after": df_after.shape[0],
        "cols_before": df_before.shape[1],
        "cols_after": df_after.shape[1],
        "added_columns": added_cols,
        "removed_columns": removed_cols,
    }
