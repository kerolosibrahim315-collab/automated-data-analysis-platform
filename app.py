import streamlit as st
import pandas as pd

from modules.data_loader import (
    load_dataset,
    get_excel_sheets,
    load_excel_sheet,
    get_column_types,
    get_dataset_summary,
)
from modules.cleaner import (
    get_missing_summary,
    replace_missing_tokens,
    handle_missing_values,
    detect_duplicates,
    remove_duplicates,
    detect_text_inconsistencies,
    clean_text_columns,
    convert_column_type,
    detect_outliers_iqr,
    handle_outliers_iqr,
)
from modules.eda import (
    get_descriptive_stats,
    get_frequency_distribution,
    detect_multivalue_columns,
    group_by_aggregation,
    compute_correlation_matrix,
    analyze_relationship,
)
from modules.visualizer import create_chart, chart_to_html_bytes
from modules.preprocessor import (
    apply_label_encoding,
    apply_one_hot_encoding,
    apply_scaling,
    get_preprocessing_preview,
)
from modules.exporter import (
    dataframe_to_csv_bytes,
    dataframe_to_excel_bytes,
    generate_pdf_report,
)

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Automated Data Analysis & Visualization Platform",
    page_icon="📊",
    layout="wide",
)

# ---------------- Session State ----------------
def init_state():
    defaults = {
        "raw_df": None,
        "df": None,
        "dataset_name": None,
        "file_id": None,
        "selected_sheet": None,
        "cleaning_log": [],
        "last_fig": None,
        "last_fig_name": "chart",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()

# ---------------- Sidebar: Upload & Navigation ----------------
st.sidebar.title("📊 Data Analysis Platform")
uploaded_file = st.sidebar.file_uploader(
    "Upload CSV or Excel Dataset",
    type=["csv", "xlsx", "xls"],
)

if uploaded_file is not None:
    file_id = f"{uploaded_file.name}_{uploaded_file.size}"
    try:
        if uploaded_file.name.lower().endswith((".xlsx", ".xls")):
            sheets = get_excel_sheets(uploaded_file)
            sheet = st.sidebar.selectbox("Select Excel Sheet", sheets)
        else:
            sheet = None

        if st.session_state.file_id != file_id or st.session_state.selected_sheet != sheet:
            if sheet is not None:
                loaded_df = load_excel_sheet(uploaded_file, sheet)
            else:
                loaded_df, _ = load_dataset(uploaded_file)
            st.session_state.raw_df = loaded_df.copy()
            st.session_state.df = loaded_df.copy()
            st.session_state.dataset_name = uploaded_file.name
            st.session_state.file_id = file_id
            st.session_state.selected_sheet = sheet
            st.session_state.cleaning_log = [f"Loaded dataset '{uploaded_file.name}' ({loaded_df.shape[0]:,} rows, {loaded_df.shape[1]} cols)."]
            st.session_state.last_fig = None
    except Exception as e:
        st.sidebar.error(f"Error loading file: {e}")

st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Data Explorer",
        "Data Cleaning",
        "Exploratory Data Analysis",
        "Visualization",
        "Data Preprocessing",
        "Export & Download",
    ],
)

if st.session_state.df is not None:
    st.sidebar.markdown("---")
    if st.sidebar.button("🔄 Reset to Raw Dataset", use_container_width=True):
        st.session_state.df = st.session_state.raw_df.copy()
        st.session_state.cleaning_log = [f"Reset dataset '{st.session_state.dataset_name}' to original state."]
        st.rerun()

# ---------------- Guard if no dataset uploaded ----------------
if st.session_state.df is None:
    st.title("Automated Data Analysis & Visualization Platform")
    st.info("Upload any CSV or Excel dataset from the sidebar to start exploring, cleaning, analyzing, and visualizing dynamically.")
    st.stop()

df = st.session_state.df
col_types = get_column_types(df)

# ==========================================================
# 1. DASHBOARD
# ==========================================================
if page == "Dashboard":
    st.title("📌 Dashboard Overview")
    st.caption(f"Active Dataset: **{st.session_state.dataset_name}**")

    raw_df = st.session_state.raw_df
    total_missing = int(df.isna().sum().sum())
    exact_dups = int(df.duplicated().sum())
    completeness = round((1 - total_missing / max(1, df.size)) * 100, 2)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", f"{df.shape[0]:,}", delta=df.shape[0] - raw_df.shape[0])
    c2.metric("Columns", f"{df.shape[1]}", delta=df.shape[1] - raw_df.shape[1])
    c3.metric("Missing Cells", f"{total_missing:,}")
    c4.metric("Exact Duplicates", f"{exact_dups:,}")
    c5.metric("Data Completeness", f"{completeness}%")

    st.markdown("### Column Type Breakdown")
    t1, t2, t3 = st.columns(3)
    t1.info(f"**Numerical ({len(col_types['numerical'])}):**\n\n" + (", ".join(col_types["numerical"]) if col_types["numerical"] else "None"))
    t2.info(f"**Categorical ({len(col_types['categorical'])}):**\n\n" + (", ".join(col_types["categorical"]) if col_types["categorical"] else "None"))
    t3.info(f"**Datetime ({len(col_types['datetime'])}):**\n\n" + (", ".join(col_types["datetime"]) if col_types["datetime"] else "None"))

    st.markdown("### Quick Data Quality Check (Missing Values)")
    miss_df = get_missing_summary(df)
    if miss_df.empty:
        st.success("Great! No missing values detected in the current dataset.")
    else:
        st.dataframe(miss_df, use_container_width=True)

    st.markdown("### Applied Operations Log")
    for log_item in st.session_state.cleaning_log[-10:]:
        st.write(f"- {log_item}")

# ==========================================================
# 2. DATA EXPLORER
# ==========================================================
elif page == "Data Explorer":
    st.title("🔎 Data Explorer")
    summary = get_dataset_summary(df)

    st.subheader("Dataset Schema & Types")
    st.dataframe(summary["schema_df"], use_container_width=True)

    tab_head, tab_tail, tab_num, tab_cat = st.tabs([
        "First Rows (Head)",
        "Last Rows (Tail)",
        "Numeric Summary",
        "Categorical Summary",
    ])
    with tab_head:
        st.dataframe(summary["head"], use_container_width=True)
    with tab_tail:
        st.dataframe(summary["tail"], use_container_width=True)
    with tab_num:
        if not summary["numeric_desc"].empty:
            st.dataframe(summary["numeric_desc"], use_container_width=True)
        else:
            st.info("No numeric columns available.")
    with tab_cat:
        if not summary["categorical_desc"].empty:
            st.dataframe(summary["categorical_desc"], use_container_width=True)
        else:
            st.info("No categorical columns available.")

    with st.expander("Interactive Row Filter"):
        filter_col = st.selectbox("Filter by Column", df.columns)
        unique_vals = df[filter_col].dropna().unique().tolist()
        if len(unique_vals) <= 50:
            selected_vals = st.multiselect("Select Values", unique_vals)
            filtered = df[df[filter_col].isin(selected_vals)] if selected_vals else df
        else:
            keyword = st.text_input("Search text contains:")
            filtered = df[df[filter_col].astype(str).str.contains(keyword, case=False, na=False)] if keyword else df
        st.write(f"Showing **{len(filtered):,}** of **{len(df):,}** rows.")
        st.dataframe(filtered.head(100), use_container_width=True)

# ==========================================================
# 3. DATA CLEANING
# ==========================================================
elif page == "Data Cleaning":
    st.title("🧹 Data Cleaning")

    tabs = st.tabs([
        "Missing Values",
        "Duplicates",
        "Text Formatting",
        "Data Types",
        "IQR Outliers",
    ])

    # --- Missing Values ---
    with tabs[0]:
        st.subheader("1. Convert Placeholder Strings to NaN")
        st.caption("Handles values like 'Unknown', 'N/A', 'Not Specified', 'null', '-', etc.")
        tok_cols = st.multiselect("Select columns (leave empty for all text columns)", col_types["categorical"], key="tok_cols")
        if st.button("Convert Unknown/N/A Tokens to NaN"):
            new_df, count = replace_missing_tokens(df, columns=tok_cols or None)
            st.session_state.df = new_df
            st.session_state.cleaning_log.append(f"Converted {count:,} placeholder tokens to NaN.")
            st.success(f"Converted {count:,} placeholder cells to NaN.")
            st.rerun()

        st.markdown("---")
        st.subheader("2. Handle Missing Values")
        miss_df = get_missing_summary(df)
        if miss_df.empty:
            st.success("No missing values remaining!")
        else:
            st.dataframe(miss_df, use_container_width=True)
            m_cols = st.multiselect("Select Columns to Clean", miss_df["Column"].tolist(), key="miss_cols")
            strategy = st.selectbox(
                "Strategy",
                ["Drop Rows", "Mean", "Median", "Mode", "Forward Fill", "Backward Fill", "Custom Value"],
            )
            custom_val = st.text_input("Custom Fill Value") if strategy == "Custom Value" else None
            if st.button("Apply Missing Value Strategy"):
                if not m_cols:
                    st.warning("Please select at least one column.")
                else:
                    try:
                        st.session_state.df = handle_missing_values(df, m_cols, strategy, custom_val)
                        st.session_state.cleaning_log.append(f"Handled missing values in {m_cols} using '{strategy}'.")
                        st.success("Missing values updated.")
                        st.rerun()
                    except Exception as e:
                        st.error(str(e))

    # --- Duplicates ---
    with tabs[1]:
        st.subheader("Detect & Remove Duplicates")
        exclude_cols = st.multiselect(
            "Exclude ID column(s) to detect partial duplicates (e.g., ResponseId with _DUP suffix)",
            df.columns.tolist(),
        )
        dup_info = detect_duplicates(df, exclude_cols=exclude_cols or None)
        d1, d2 = st.columns(2)
        d1.metric("Exact Duplicate Rows", dup_info["exact_count"])
        d2.metric("Partial Duplicate Rows", dup_info["partial_count"])

        if st.button("Remove Detected Duplicates"):
            new_df, removed = remove_duplicates(df, exclude_cols=exclude_cols or None)
            st.session_state.df = new_df
            st.session_state.cleaning_log.append(f"Removed {removed:,} duplicate rows (excluded ID cols: {exclude_cols or 'None'}).")
            st.success(f"Removed {removed:,} duplicate rows.")
            st.rerun()

    # --- Text Formatting ---
    with tabs[2]:
        st.subheader("Standardize Text Formatting")
        incons_df = detect_text_inconsistencies(df)
        if not incons_df.empty:
            st.dataframe(incons_df, use_container_width=True)
        else:
            st.success("No major casing or whitespace inconsistencies detected.")

        t_cols = st.multiselect("Select Text Columns to Clean", col_types["categorical"], key="text_clean_cols")
        strip_spaces = st.checkbox("Trim extra spaces", value=True)
        case_mode = st.selectbox("Case Normalization", ["None", "Title Case", "Lowercase", "Uppercase"])
        if st.button("Clean Selected Text Columns"):
            if not t_cols:
                st.warning("Please select at least one text column.")
            else:
                st.session_state.df = clean_text_columns(df, t_cols, strip_spaces=strip_spaces, case_mode=case_mode)
                st.session_state.cleaning_log.append(f"Cleaned text formatting in {t_cols} (strip={strip_spaces}, case={case_mode}).")
                st.success("Text formatting cleaned.")
                st.rerun()

    # --- Data Types ---
    with tabs[3]:
        st.subheader("Convert Column Data Types")
        c_col = st.selectbox("Select Column", df.columns.tolist(), key="dtype_col")
        st.caption(f"Current dtype: `{df[c_col].dtype}`")
        target_type = st.selectbox("Target Type", ["numeric", "datetime", "string", "category"])
        if st.button("Convert Data Type"):
            try:
                new_df, coerced = convert_column_type(df, c_col, target_type)
                st.session_state.df = new_df
                st.session_state.cleaning_log.append(f"Converted '{c_col}' to '{target_type}' ({coerced} invalid values set to NaN).")
                st.success(f"Converted '{c_col}' to {target_type}. Invalid entries converted to NaN: {coerced}")
                st.rerun()
            except Exception as e:
                st.error(str(e))

    # --- IQR Outliers ---
    with tabs[4]:
        st.subheader("Detect & Handle Outliers (IQR Method)")
        if not col_types["numerical"]:
            st.info("No numeric columns available. Convert a column to 'numeric' first if needed.")
        else:
            o_col = st.selectbox("Select Numeric Column", col_types["numerical"], key="outlier_col")
            mult = st.slider("IQR Multiplier", 1.0, 3.0, 1.5, 0.1)
            info = detect_outliers_iqr(df, o_col, multiplier=mult)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Lower Bound", info["lower_bound"])
            m2.metric("Upper Bound", info["upper_bound"])
            m3.metric("Outliers Found", info["outlier_count"])
            m4.metric("Outliers %", f"{info['outlier_pct']}%")

            if info["outlier_count"] > 0:
                st.dataframe(info["outlier_rows"].head(20), use_container_width=True)
                method = st.radio("Handling Method", ["cap", "remove"], horizontal=True)
                if st.button("Apply Outlier Handling"):
                    new_df, cnt = handle_outliers_iqr(df, o_col, method=method, multiplier=mult)
                    st.session_state.df = new_df
                    st.session_state.cleaning_log.append(f"Handled {cnt:,} IQR outliers in '{o_col}' using '{method}'.")
                    st.success(f"Applied '{method}' on {cnt:,} outlier rows in '{o_col}'.")
                    st.rerun()

# ==========================================================
# 4. EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================================
elif page == "Exploratory Data Analysis":
    st.title("📈 Exploratory Data Analysis")

    eda_tabs = st.tabs([
        "Descriptive Stats",
        "Frequency & Multi-Value",
        "Group-By & Aggregation",
        "Correlation",
        "Column Relationships",
    ])

    with eda_tabs[0]:
        st.subheader("Descriptive Statistics (Mean, Median, Mode, Std, Min, Max)")
        stats_df = get_descriptive_stats(df)
        if stats_df.empty:
            st.info("No numeric columns available.")
        else:
            st.dataframe(stats_df, use_container_width=True)

    with eda_tabs[1]:
        st.subheader("Frequency Distribution")
        mv_cols = detect_multivalue_columns(df, delimiter=";")
        if mv_cols:
            st.caption(f"Auto-detected semicolon-separated columns: {', '.join(mv_cols)}")
        f_col = st.selectbox("Select Column", df.columns.tolist(), key="freq_col")
        split_multi = st.checkbox("Split multi-value cells by ';'", value=(f_col in mv_cols))
        top_n = st.slider("Top N Values", 5, 40, 15, key="freq_topn")
        freq_df = get_frequency_distribution(df, f_col, top_n=top_n, delimiter=";" if split_multi else None)
        st.dataframe(freq_df, use_container_width=True)
        st.bar_chart(freq_df.set_index("Value")["Count"])

    with eda_tabs[2]:
        st.subheader("Group-By & Aggregation")
        if not col_types["numerical"]:
            st.info("No numeric columns available for aggregation.")
        else:
            g_col = st.selectbox("Group By Column", df.columns.tolist(), key="grp_col")
            t_col = st.selectbox("Target Numeric Column", col_types["numerical"], key="grp_target")
            agg_fn = st.selectbox("Aggregation Function", ["mean", "median", "sum", "count", "min", "max", "std"])
            g_top = st.slider("Top N Groups", 5, 30, 15, key="grp_topn")
            try:
                g_df = group_by_aggregation(df, g_col, t_col, agg_func=agg_fn, top_n=g_top)
                st.dataframe(g_df, use_container_width=True)
            except Exception as e:
                st.error(str(e))

    with eda_tabs[3]:
        st.subheader("Correlation Matrix")
        corr_method = st.selectbox("Correlation Method", ["pearson", "spearman", "kendall"])
        corr_df = compute_correlation_matrix(df, method=corr_method)
        if corr_df.empty:
            st.info("At least two numeric columns are required for correlation analysis.")
        else:
            st.dataframe(corr_df, use_container_width=True)

    with eda_tabs[4]:
        st.subheader("Relationship Analysis Between Two Columns")
        r_col_x = st.selectbox("Column X", df.columns.tolist(), key="rel_x")
        r_col_y = st.selectbox("Column Y", df.columns.tolist(), index=min(1, len(df.columns) - 1), key="rel_y")
        if st.button("Analyze Relationship"):
            res = analyze_relationship(df, r_col_x, r_col_y)
            st.write(f"**Relationship Type:** `{res['type']}`")
            if res["type"] == "numeric_vs_numeric":
                c1, c2, c3 = st.columns(3)
                c1.metric("Pearson r", res["pearson"])
                c2.metric("Spearman ρ", res["spearman"])
                c3.metric("Valid Pairs", res["sample_size"])
            st.dataframe(res["table"], use_container_width=True)

# ==========================================================
# 5. VISUALIZATION
# ==========================================================
elif page == "Visualization":
    st.title("📊 Interactive Data Visualization")

    chart_type = st.selectbox(
        "Chart Type",
        [
            "Histogram",
            "Bar Chart",
            "Pie Chart",
            "Box Plot",
            "Scatter Plot",
            "Line Chart",
            "Correlation Heatmap",
        ],
    )

    all_cols = df.columns.tolist()
    num_cols = col_types["numerical"]
    x_col, y_col, color_col = None, None, None
    top_n, nbins = 15, 30

    c1, c2, c3 = st.columns(3)
    if chart_type in ["Histogram", "Bar Chart", "Pie Chart"]:
        x_col = c1.selectbox("X Column", all_cols)
        if chart_type == "Bar Chart":
            y_choice = c2.selectbox("Y Column (optional mean aggregation)", ["(Count)"] + num_cols)
            y_col = None if y_choice == "(Count)" else y_choice
            top_n = c3.slider("Top N", 5, 30, 15)
        elif chart_type == "Pie Chart":
            top_n = c2.slider("Top N", 3, 20, 10)
        elif chart_type == "Histogram":
            nbins = c2.slider("Bins", 10, 80, 30)
            c_choice = c3.selectbox("Color (optional)", ["(None)"] + col_types["categorical"])
            color_col = None if c_choice == "(None)" else c_choice

    elif chart_type == "Box Plot":
        if not num_cols:
            st.warning("No numeric columns available for Box Plot.")
            st.stop()
        y_col = c1.selectbox("Y Column (numeric)", num_cols)
        x_choice = c2.selectbox("Group By X (optional)", ["(None)"] + all_cols)
        x_col = None if x_choice == "(None)" else x_choice

    elif chart_type in ["Scatter Plot", "Line Chart"]:
        x_col = c1.selectbox("X Column", all_cols)
        y_col = c2.selectbox("Y Column", num_cols if num_cols else all_cols)
        if chart_type == "Scatter Plot":
            c_choice = c3.selectbox("Color (optional)", ["(None)"] + all_cols)
            color_col = None if c_choice == "(None)" else c_choice

    if st.button("Generate Chart"):
        try:
            fig = create_chart(
                df,
                chart_type=chart_type,
                x_col=x_col,
                y_col=y_col,
                color_col=color_col,
                top_n=top_n,
                nbins=nbins,
            )
            st.session_state.last_fig = fig
            st.session_state.last_fig_name = chart_type.lower().replace(" ", "_")
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(str(e))
    elif st.session_state.last_fig is not None:
        st.plotly_chart(st.session_state.last_fig, use_container_width=True)

# ==========================================================
# 6. DATA PREPROCESSING
# ==========================================================
elif page == "Data Preprocessing":
    st.title("⚙️ Data Preprocessing")

    p_tabs = st.tabs(["Label Encoding", "One-Hot Encoding", "Feature Scaling"])

    with p_tabs[0]:
        st.subheader("Label Encoding")
        le_cols = st.multiselect("Select Categorical Columns", col_types["categorical"], key="le_cols")
        le_drop = st.checkbox("Replace original column(s)", value=False, key="le_drop")
        if st.button("Apply Label Encoding"):
            if not le_cols:
                st.warning("Select at least one column.")
            else:
                new_df, mappings = apply_label_encoding(df, le_cols, drop_original=le_drop)
                prev = get_preprocessing_preview(df, new_df)
                st.session_state.df = new_df
                st.session_state.cleaning_log.append(f"Applied Label Encoding on {le_cols}.")
                st.success(f"Done! Columns: {prev['cols_before']} → {prev['cols_after']}")
                st.json(mappings)

    with p_tabs[1]:
        st.subheader("One-Hot Encoding")
        oh_cols = st.multiselect("Select Categorical Columns", col_types["categorical"], key="oh_cols")
        drop_first = st.checkbox("Drop first dummy column", value=False)
        max_u = st.number_input("Max unique values per column", min_value=2, max_value=100, value=25)
        if st.button("Apply One-Hot Encoding"):
            if not oh_cols:
                st.warning("Select at least one column.")
            else:
                new_df, skipped = apply_one_hot_encoding(df, oh_cols, drop_first=drop_first, max_unique=int(max_u))
                prev = get_preprocessing_preview(df, new_df)
                st.session_state.df = new_df
                st.session_state.cleaning_log.append(f"Applied One-Hot Encoding on {oh_cols} (skipped: {skipped}).")
                st.success(f"Done! Columns: {prev['cols_before']} → {prev['cols_after']}")
                if skipped:
                    st.warning(f"Skipped high-cardinality columns (> {max_u} unique): {skipped}")

    with p_tabs[2]:
        st.subheader("StandardScaler / MinMaxScaler")
        if not col_types["numerical"]:
            st.info("No numeric columns available for scaling.")
        else:
            sc_cols = st.multiselect("Select Numeric Columns", col_types["numerical"], key="sc_cols")
            sc_method = st.radio("Scaler Method", ["standard", "minmax"], format_func=lambda x: "StandardScaler" if x == "standard" else "MinMaxScaler", horizontal=True)
            sc_replace = st.checkbox("Replace original column(s)", value=False, key="sc_replace")
            if st.button("Apply Scaling"):
                if not sc_cols:
                    st.warning("Select at least one numeric column.")
                else:
                    new_df, scaled = apply_scaling(df, sc_cols, method=sc_method, replace_original=sc_replace)
                    st.session_state.df = new_df
                    st.session_state.cleaning_log.append(f"Applied {sc_method} scaling on {scaled}.")
                    st.success(f"Scaled columns: {scaled}")

# ==========================================================
# 7. EXPORT & DOWNLOAD
# ==========================================================
elif page == "Export & Download":
    st.title("💾 Export & Download")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Cleaned Dataset")
        csv_bytes = dataframe_to_csv_bytes(df)
        st.download_button(
            "⬇️ Download CSV",
            data=csv_bytes,
            file_name=f"cleaned_{st.session_state.dataset_name.rsplit('.', 1)[0]}.csv",
            mime="text/csv",
            use_container_width=True,
        )

        xlsx_bytes = dataframe_to_excel_bytes(df)
        st.download_button(
            "⬇️ Download Excel (.xlsx)",
            data=xlsx_bytes,
            file_name=f"cleaned_{st.session_state.dataset_name.rsplit('.', 1)[0]}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    with c2:
        st.subheader("Analysis Report & Chart")
        if st.button("Generate PDF Analysis Report", use_container_width=True):
            pdf_bytes = generate_pdf_report(
                df_raw=st.session_state.raw_df,
                df_current=df,
                dataset_name=st.session_state.dataset_name,
                cleaning_log=st.session_state.cleaning_log,
            )
            st.download_button(
                "⬇️ Download PDF Report",
                data=pdf_bytes,
                file_name=f"report_{st.session_state.dataset_name.rsplit('.', 1)[0]}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        if st.session_state.last_fig is not None:
            html_bytes = chart_to_html_bytes(st.session_state.last_fig)
            st.download_button(
                "⬇️ Download Last Chart (Interactive HTML)",
                data=html_bytes,
                file_name=f"{st.session_state.last_fig_name}.html",
                mime="text/html",
                use_container_width=True,
            )
        else:
            st.info("Generate a chart in the Visualization page first to download it here.")
