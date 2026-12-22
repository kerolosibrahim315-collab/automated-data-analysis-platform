import io
import pandas as pd
from datetime import datetime
from fpdf import FPDF


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert a DataFrame to UTF-8 CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")


def dataframe_to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Cleaned Data") -> bytes:
    """Convert a DataFrame to Excel (.xlsx) bytes."""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name[:31])
    output.seek(0)
    return output.getvalue()


def _safe_text(text: str) -> str:
    """Sanitize text for standard PDF latin-1 fonts."""
    return str(text).encode("latin-1", errors="replace").decode("latin-1")


def generate_pdf_report(
    df_raw: pd.DataFrame,
    df_current: pd.DataFrame,
    dataset_name: str = "Uploaded Dataset",
    cleaning_log: list | None = None,
) -> bytes:
    """Generate an automatic Data Quality & Analysis PDF report using fpdf2."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Title
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(pdf.epw, 10, _safe_text("Automated Data Analysis Report"), align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(pdf.epw, 6, _safe_text(f"Dataset: {dataset_name}"), align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(
        pdf.epw, 6,
        _safe_text(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M')}"),
        align="C", new_x="LMARGIN", new_y="NEXT",
    )
    pdf.ln(6)

    # Section 1: Overview Comparison
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(pdf.epw, 8, "1. Dataset Overview (Before vs After)", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)

    raw_rows, raw_cols = df_raw.shape
    cur_rows, cur_cols = df_current.shape
    raw_missing = int(df_raw.isna().sum().sum())
    cur_missing = int(df_current.isna().sum().sum())
    raw_dups = int(df_raw.duplicated().sum())
    cur_dups = int(df_current.duplicated().sum())

    overview_lines = [
        f"Raw Dataset: {raw_rows:,} rows | {raw_cols} columns | {raw_missing:,} missing cells | {raw_dups:,} exact duplicates",
        f"Current Dataset: {cur_rows:,} rows | {cur_cols} columns | {cur_missing:,} missing cells | {cur_dups:,} exact duplicates",
    ]
    for line in overview_lines:
        pdf.cell(pdf.epw, 6, _safe_text(line), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # Section 2: Cleaning & Preprocessing Log
    if cleaning_log:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(pdf.epw, 8, "2. Applied Operations Log", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)
        for item in cleaning_log[-20:]:
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(pdf.epw, 5, _safe_text(f"- {item}"), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(4)

    # Section 3: Missing Values Summary (Top 15)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(pdf.epw, 8, "3. Missing Values Summary (Current Data)", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    missing = df_current.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False).head(15)
    if missing.empty:
        pdf.cell(pdf.epw, 6, "No missing values remaining in the current dataset.", new_x="LMARGIN", new_y="NEXT")
    else:
        for col, cnt in missing.items():
            pct = round(cnt / cur_rows * 100, 2) if cur_rows > 0 else 0
            pdf.cell(pdf.epw, 5, _safe_text(f"- {col}: {cnt:,} missing ({pct}%)"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # Section 4: Numeric Descriptive Statistics
    num_df = df_current.select_dtypes(include=["number"])
    if not num_df.empty:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(pdf.epw, 8, "4. Numeric Descriptive Statistics", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "B", 8)
        col_widths = [50, 22, 24, 24, 24, 24, 22]
        headers = ["Column", "Count", "Mean", "Median", "Std", "Min", "Max"]
        for w, h in zip(col_widths, headers):
            pdf.cell(w, 6, h, border=1)
        pdf.ln()

        pdf.set_font("Helvetica", "", 8)
        for col in num_df.columns[:20]:
            s = num_df[col].dropna()
            if s.empty:
                continue
            vals = [
                _safe_text(col[:26]),
                str(int(s.count())),
                f"{s.mean():.2f}",
                f"{s.median():.2f}",
                f"{s.std():.2f}",
                f"{s.min():.2f}",
                f"{s.max():.2f}",
            ]
            for w, v in zip(col_widths, vals):
                pdf.cell(w, 6, v, border=1)
            pdf.ln()

    output = pdf.output()
    return bytes(output) if not isinstance(output, (bytes, bytearray)) else bytes(output)
