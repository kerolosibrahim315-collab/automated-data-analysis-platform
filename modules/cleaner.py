import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple

DEFAULT_MISSING_TOKENS = [
    "unknown", "n/a", "na", "null", "none", "not specified",
    "not available", "missing", "-", "--", ""
]


def get_missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary table of missing values per column."""
    missing_count = df.isna().sum()
    missing_pct = (missing_count / len(df) * 100).round(2) if len(df) > 0 else 0
    summary = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Count": missing_count.values,
        "Missing %": missing_pct.values,
    })
    summary = summary[summary["Missing Count"] > 0].sort_values(
        by="Missing Count", ascending=False
    ).reset_index(drop=True)
    return summary


def replace_missing_tokens(
    df: pd.DataFrame,
    columns: List[str] | None = None,
    tokens: List[str] | None = None,
) -> Tuple[pd.DataFrame, int]:
    """
    Convert placeholder strings (e.g., 'Unknown', 'N/A', 'Not Specified')
    into proper NaN values. Case-insensitive and ignores outer spaces.
    """
    df_clean = df.copy()
    target_cols = columns if columns else df_clean.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()
    token_set = {t.strip().lower() for t in (tokens or DEFAULT_MISSING_TOKENS)}

    replaced_count = 0
    for col in target_cols:
        if col not in df_clean.columns:
            continue
        series_str = df_clean[col].astype(str).str.strip().str.lower()
        mask = df_clean[col].notna() & series_str.isin(token_set)
        count = int(mask.sum())
        if count > 0:
            df_clean.loc[mask, col] = np.nan
            replaced_count += count

    return df_clean, replaced_count


def handle_missing_values(
    df: pd.DataFrame,
    columns: List[str],
    strategy: str,
    custom_value: Any = None,
) -> pd.DataFrame:
    """
    Handle missing values in selected columns.
    Supported strategies:
      - 'Drop Rows'
      - 'Mean'
      - 'Median'
      - 'Mode'
      - 'Forward Fill'
      - 'Backward Fill'
      - 'Custom Value'
    """
    df_clean = df.copy()
    if not columns:
        return df_clean

    if strategy == "Drop Rows":
        return df_clean.dropna(subset=columns).reset_index(drop=True)

    for col in columns:
        if col not in df_clean.columns:
            continue
        if strategy == "Mean" and pd.api.types.is_numeric_dtype(df_clean[col]):
            df_clean[col] = df_clean[col].fillna(df_clean[col].mean())
        elif strategy == "Median" and pd.api.types.is_numeric_dtype(df_clean[col]):
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())
        elif strategy == "Mode":
            mode_vals = df_clean[col].mode(dropna=True)
            if not mode_vals.empty:
                df_clean[col] = df_clean[col].fillna(mode_vals.iloc[0])
        elif strategy == "Forward Fill":
            df_clean[col] = df_clean[col].ffill()
        elif strategy == "Backward Fill":
            df_clean[col] = df_clean[col].bfill()
        elif strategy == "Custom Value":
            df_clean[col] = df_clean[col].fillna(custom_value)

    return df_clean


def detect_duplicates(
    df: pd.DataFrame,
    exclude_cols: List[str] | None = None,
) -> Dict[str, Any]:
    """
    Detect exact duplicates and optional partial duplicates
    (e.g., ignoring an ID column that may have a '_DUP' suffix).
    """
    exact_mask = df.duplicated(keep="first")
    exact_count = int(exact_mask.sum())

    partial_count = 0
    partial_indices: List[Any] = []
    if exclude_cols:
        subset_cols = [c for c in df.columns if c not in exclude_cols]
        if subset_cols:
            partial_mask = df.duplicated(subset=subset_cols, keep="first") & (~exact_mask)
            partial_count = int(partial_mask.sum())
            partial_indices = df.index[partial_mask].tolist()

    return {
        "exact_count": exact_count,
        "partial_count": partial_count,
        "partial_indices": partial_indices,
    }


def remove_duplicates(
    df: pd.DataFrame,
    exclude_cols: List[str] | None = None,
) -> Tuple[pd.DataFrame, int]:
    """Remove exact duplicates, or partial duplicates if exclude_cols are provided."""
    before = len(df)
    if exclude_cols:
        subset_cols = [c for c in df.columns if c not in exclude_cols]
        df_clean = df.drop_duplicates(subset=subset_cols, keep="first").reset_index(drop=True)
    else:
        df_clean = df.drop_duplicates(keep="first").reset_index(drop=True)
    removed = before - len(df_clean)
    return df_clean, removed


def detect_text_inconsistencies(df: pd.DataFrame) -> pd.DataFrame:
    """Detect text columns with leading/trailing spaces or mixed casing duplicates."""
    rows = []
    text_cols = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    for col in text_cols:
        non_null = df[col].dropna().astype(str)
        if non_null.empty:
            continue
        has_spaces = int((non_null != non_null.str.strip()).sum())
        raw_unique = non_null.nunique()
        norm_unique = non_null.str.strip().str.lower().nunique()
        case_diff = raw_unique - norm_unique
        if has_spaces > 0 or case_diff > 0:
            rows.append({
                "Column": col,
                "Extra Spaces Rows": has_spaces,
                "Raw Unique Values": raw_unique,
                "Normalized Unique Values": norm_unique,
                "Inconsistent Variants": case_diff,
            })
    return pd.DataFrame(rows)


def clean_text_columns(
    df: pd.DataFrame,
    columns: List[str],
    strip_spaces: bool = True,
    case_mode: str = "None",
) -> pd.DataFrame:
    """
    Standardize text formatting in selected columns.
    case_mode: 'None', 'Title Case', 'Lowercase', 'Uppercase'
    """
    df_clean = df.copy()
    for col in columns:
        if col not in df_clean.columns:
            continue
        mask = df_clean[col].notna()
        s = df_clean.loc[mask, col].astype(str)
        if strip_spaces:
            s = s.str.strip().str.replace(r"\s+", " ", regex=True)
        if case_mode == "Title Case":
            s = s.str.title()
        elif case_mode == "Lowercase":
            s = s.str.lower()
        elif case_mode == "Uppercase":
            s = s.str.upper()
        df_clean.loc[mask, col] = s
    return df_clean


def convert_column_type(
    df: pd.DataFrame,
    column: str,
    target_type: str,
) -> Tuple[pd.DataFrame, int]:
    """
    Convert a column to 'numeric', 'string', 'category', or 'datetime'.
    Returns (updated_df, coerced_nan_count).
    """
    df_clean = df.copy()
    before_na = int(df_clean[column].isna().sum())

    if target_type == "numeric":
        s = df_clean[column].astype(str).str.strip().str.replace(",", "", regex=False)
        df_clean[column] = pd.to_numeric(s, errors="coerce")
    elif target_type == "datetime":
        df_clean[column] = pd.to_datetime(df_clean[column], errors="coerce")
    elif target_type == "string":
        df_clean[column] = df_clean[column].astype("string")
    elif target_type == "category":
        df_clean[column] = df_clean[column].astype("category")
    else:
        raise ValueError(f"Unsupported target type: {target_type}")

    after_na = int(df_clean[column].isna().sum())
    coerced_nans = max(0, after_na - before_na)
    return df_clean, coerced_nans


def detect_outliers_iqr(
    df: pd.DataFrame,
    column: str,
    multiplier: float = 1.5,
) -> Dict[str, Any]:
    """Detect outliers in a numeric column using the IQR method."""
    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError(f"Column '{column}' must be numeric for IQR outlier detection.")

    series = df[column].dropna()
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr

    mask = (df[column] < lower) | (df[column] > upper)
    count = int(mask.sum())
    pct = round(count / len(series) * 100, 2) if len(series) > 0 else 0.0

    return {
        "column": column,
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "lower_bound": round(lower, 4),
        "upper_bound": round(upper, 4),
        "outlier_count": count,
        "outlier_pct": pct,
        "outlier_rows": df[mask],
    }


def handle_outliers_iqr(
    df: pd.DataFrame,
    column: str,
    method: str = "cap",
    multiplier: float = 1.5,
) -> Tuple[pd.DataFrame, int]:
    """
    Handle IQR outliers by either capping (winsorizing) or removing rows.
    method: 'cap' or 'remove'
    """
    stats = detect_outliers_iqr(df, column, multiplier=multiplier)
    lower = stats["lower_bound"]
    upper = stats["upper_bound"]
    count = stats["outlier_count"]

    df_clean = df.copy()
    if method == "cap":
        df_clean[column] = df_clean[column].clip(lower=lower, upper=upper)
    elif method == "remove":
        mask = (df_clean[column] >= lower) & (df_clean[column] <= upper) | df_clean[column].isna()
        df_clean = df_clean[mask].reset_index(drop=True)
    else:
        raise ValueError("Method must be 'cap' or 'remove'.")

    return df_clean, count
