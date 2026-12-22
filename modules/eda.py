import pandas as pd
import numpy as np
from typing import List, Dict, Any


def get_descriptive_stats(df: pd.DataFrame, columns: List[str] | None = None) -> pd.DataFrame:
    """Compute Mean, Median, Mode, Std, Min, Max, Q1, Q3, and Non-Null Count for numeric columns."""
    num_df = df.select_dtypes(include=["number"])
    if columns:
        valid_cols = [c for c in columns if c in num_df.columns]
        num_df = num_df[valid_cols]

    if num_df.empty:
        return pd.DataFrame()

    rows = []
    for col in num_df.columns:
        s = num_df[col].dropna()
        if s.empty:
            continue
        mode_vals = s.mode()
        mode_val = round(float(mode_vals.iloc[0]), 4) if not mode_vals.empty else np.nan
        rows.append({
            "Column": col,
            "Count": int(s.count()),
            "Mean": round(float(s.mean()), 4),
            "Median": round(float(s.median()), 4),
            "Mode": mode_val,
            "Std Dev": round(float(s.std()), 4),
            "Min": round(float(s.min()), 4),
            "Q1 (25%)": round(float(s.quantile(0.25)), 4),
            "Q3 (75%)": round(float(s.quantile(0.75)), 4),
            "Max": round(float(s.max()), 4),
        })

    return pd.DataFrame(rows)


def get_frequency_distribution(
    df: pd.DataFrame,
    column: str,
    top_n: int = 20,
    delimiter: str | None = None,
) -> pd.DataFrame:
    """
    Calculate frequency counts and percentages for a column.
    If delimiter is provided (e.g., ';'), splits multi-value cells before counting.
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in dataset.")

    s = df[column].dropna()
    if delimiter:
        s = s.astype(str).str.split(delimiter).explode().str.strip()
        s = s[s != ""]

    counts = s.value_counts().head(top_n)
    total = len(s) if len(s) > 0 else 1
    pcts = (counts / total * 100).round(2)

    return pd.DataFrame({
        "Value": counts.index.astype(str),
        "Count": counts.values,
        "Percentage %": pcts.values,
    })


def detect_multivalue_columns(df: pd.DataFrame, delimiter: str = ";") -> List[str]:
    """Automatically detect text columns that likely contain delimiter-separated values."""
    detected = []
    text_cols = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    for col in text_cols:
        sample = df[col].dropna().astype(str).head(200)
        if sample.empty:
            continue
        ratio = sample.str.contains(delimiter, regex=False).mean()
        if ratio >= 0.15:
            detected.append(col)
    return detected


def group_by_aggregation(
    df: pd.DataFrame,
    group_col: str,
    target_col: str,
    agg_func: str = "mean",
    top_n: int = 20,
) -> pd.DataFrame:
    """
    Perform dynamic Group-by and aggregation.
    agg_func: 'mean', 'median', 'sum', 'count', 'min', 'max', 'std'
    """
    if group_col not in df.columns or target_col not in df.columns:
        raise ValueError("Selected columns do not exist in the dataset.")

    if agg_func != "count" and not pd.api.types.is_numeric_dtype(df[target_col]):
        raise ValueError(f"Target column '{target_col}' must be numeric for '{agg_func}'.")

    grouped = (
        df.groupby(group_col, dropna=True, observed=False)[target_col]
        .agg(agg_func)
        .reset_index()
        .rename(columns={target_col: f"{agg_func.title()} of {target_col}"})
        .sort_values(by=f"{agg_func.title()} of {target_col}", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return grouped


def compute_correlation_matrix(
    df: pd.DataFrame,
    columns: List[str] | None = None,
    method: str = "pearson",
) -> pd.DataFrame:
    """Compute correlation matrix for numeric columns ('pearson', 'spearman', 'kendall')."""
    num_df = df.select_dtypes(include=["number"])
    if columns:
        valid_cols = [c for c in columns if c in num_df.columns]
        num_df = num_df[valid_cols]

    if num_df.shape[1] < 2:
        return pd.DataFrame()

    return num_df.corr(method=method).round(4)


def analyze_relationship(df: pd.DataFrame, col_x: str, col_y: str) -> Dict[str, Any]:
    """
    Analyze relationship between two columns dynamically:
    - Numeric vs Numeric -> correlation coefficients
    - Categorical vs Numeric -> summary stats per category
    - Categorical vs Categorical -> crosstab table
    """
    x_num = pd.api.types.is_numeric_dtype(df[col_x])
    y_num = pd.api.types.is_numeric_dtype(df[col_y])

    if x_num and y_num:
        sub = df[[col_x, col_y]].dropna()
        pearson = round(float(sub[col_x].corr(sub[col_y], method="pearson")), 4) if len(sub) > 1 else np.nan
        spearman = round(float(sub[col_x].corr(sub[col_y], method="spearman")), 4) if len(sub) > 1 else np.nan
        return {
            "type": "numeric_vs_numeric",
            "pearson": pearson,
            "spearman": spearman,
            "sample_size": len(sub),
            "table": sub.head(50),
        }

    elif (not x_num and y_num) or (x_num and not y_num):
        cat_col, num_col = (col_x, col_y) if not x_num else (col_y, col_x)
        summary = (
            df.groupby(cat_col, dropna=True, observed=False)[num_col]
            .agg(["count", "mean", "median", "std", "min", "max"])
            .round(2)
            .sort_values(by="count", ascending=False)
            .head(20)
            .reset_index()
        )
        return {
            "type": "categorical_vs_numeric",
            "cat_col": cat_col,
            "num_col": num_col,
            "table": summary,
        }

    else:
        top_x = df[col_x].value_counts().head(10).index
        top_y = df[col_y].value_counts().head(10).index
        sub = df[df[col_x].isin(top_x) & df[col_y].isin(top_y)]
        ct = pd.crosstab(sub[col_x], sub[col_y])
        return {
            "type": "categorical_vs_categorical",
            "table": ct,
        }
