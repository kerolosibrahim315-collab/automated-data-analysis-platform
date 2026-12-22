# Automated Data Analysis & Visualization Platform

A dynamic, interactive web application built with **Python** and **Streamlit** that lets users upload any CSV or Excel dataset and run a complete data analysis workflow directly from the browser—without changing a single line of source code.

This project was developed to automate common data science tasks including exploration, cleaning, statistical analysis, visualization, preprocessing, and reporting in one clean interface.

---

## Key Features

The application is organized into **7 main sections**:

### 1. Dashboard
- High-level overview of the currently loaded dataset (rows, columns, missing values, duplicates, and applied operations log).

### 2. Data Explorer
- Supports uploading **CSV** and **Excel (`.xlsx` / `.xls`)** files.
- Displays dataset dimensions, column names, data types, first and last rows, numerical vs. categorical columns, and quick descriptive statistics.

### 3. Data Cleaning
- Detect and handle **missing values** using multiple strategies (such as median imputation).
- Detect and remove **duplicate rows**.
- Convert column **data types**.
- Detect and handle **outliers using the IQR method**.
- Every cleaning action is user-controlled and logged.

### 4. Exploratory Data Analysis (EDA)
- **Descriptive Stats:** Mean, median, mode, standard deviation, min, and max.
- **Frequency & Multi-Value:** Inspects category counts and handles semicolon-separated multi-value columns.
- **Group-By & Aggregation:** Summarize metrics across categories.
- **Correlation Matrix:** Supports **Pearson**, **Spearman**, and **Kendall** correlation methods.
- **Column Relationships:** Deep-dive pair analysis between any two selected columns (including correlation coefficients and valid pair counts).

### 5. Interactive Data Visualization
- Generate dynamic charts by choosing the chart type and columns:
  - Histogram (with adjustable bins)
  - Bar Chart
  - Pie Chart
  - Box Plot
  - Scatter Plot
  - Line Chart
  - Correlation Heatmap
- Optional color grouping for multi-dimensional plots.

### 6. Data Preprocessing
- **Label Encoding:** Convert categorical columns into numeric codes with a preview of the mapping dictionary (option to keep or replace original columns).
- **One-Hot Encoding:** Convert nominal columns into binary columns with options to **drop the first dummy column** and set a **maximum unique values limit** to protect against high-cardinality columns.
- **Feature Scaling:** Standardize or normalize numeric features using **StandardScaler** (Z-score) or **MinMaxScaler** (option to keep or replace original columns).

### 7. Export & Download
- Download the cleaned/preprocessed dataset as **CSV** or **Excel (`.xlsx`)**.
- Generate and download a **PDF Analysis Report** containing a before-vs-after overview, operations log, missing values summary, and descriptive statistics.
- Download the last generated chart as an **interactive HTML** file.

---

## Project Structure

```text
automated-data-analysis-platform/
├── app.py                  # Main Streamlit application entry point
├── modules/                # Modular Python logic for each pipeline stage
├── requirements.txt        # Required Python dependencies
├── .gitignore              # Ignored cache, virtual env, and secret files
└── README.md               # Project documentation
