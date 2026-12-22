import pandas as pd
from typing import Dict, Any, Tuple


def load_dataset(uploaded_file) -> Tuple[pd.DataFrame, str]:
    """
    Load a CSV or Excel file dynamically into a pandas DataFrame.
    Returns (DataFrame, sheet_or_file_info).
    """
    file_name = uploaded_file.name.lower()

    if file_name.endswith(".csv"):
        # Handle UTF-8 or fallback encoding safely
        try:
            df = pd.read_csv(uploaded_file, low_memory=False)
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding="latin1", low_memory=False)
        return df, "CSV File"

    elif file_name.endswith((".xlsx", ".xls")):
        xls = pd.ExcelFile(uploaded_file)
        sheet_names = xls.sheet_names
        # Default to the first sheet; sheet selection can also be exposed in the UI
        df = pd.read_excel(uploaded_file, sheet_name=sheet_names[0])
        return df, f"Excel File (Sheet: {sheet_names[0]})"

    else:
        raise ValueError("Unsupported file format. Please upload a CSV or Excel (.xlsx/.xls) file.")


def get_excel_sheets(uploaded_file) -> list:
    """Return list of sheet names for an uploaded Excel file."""
    uploaded_file.seek(0)
    xls = pd.ExcelFile(uploaded_file)
    return xls.sheet_names


def load_excel_sheet(uploaded_file, sheet_name: str) -> pd.DataFrame:
    """Load a specific sheet from an uploaded Excel file."""
    uploaded_file.seek(0)
    return pd.read_excel(uploaded_file, sheet_name=sheet_name)


def get_column_types(df: pd.DataFrame) -> Dict[str, list]:
    """Automatically classify columns into numerical, categorical, and datetime."""
    numerical_cols = df.select_dtypes(include=["number"]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "bool", "string"]).columns.tolist()

    return {
        "numerical": numerical_cols,
        "categorical": categorical_cols,
        "datetime": datetime_cols,
    }


def get_dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Return core dimensions, schema, missing counts, and descriptive stats."""
    col_types = get_column_types(df)

    schema_df = pd.DataFrame({
        "Column Name": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Non-Null Count": df.notna().sum().values,
        "Missing Count": df.isna().sum().values,
        "Missing %": (df.isna().mean().values * 100).round(2),
        "Unique Values": df.nunique(dropna=True).values,
    })

    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "duplicates": int(df.duplicated().sum()),
        "memory_kb": round(df.memory_usage(deep=True).sum() / 1024, 2),
        "column_types": col_types,
        "schema_df": schema_df,
        "head": df.head(5),
        "tail": df.tail(5),
        "numeric_desc": df.describe(include=["number"]).T if col_types["numerical"] else pd.DataFrame(),
        "categorical_desc": df.describe(include=["object", "category", "bool", "string"]).T if col_types["categorical"] else pd.DataFrame(),
    }
