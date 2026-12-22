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
```

---

## Getting Started (Run Locally)

### 1. Clone the repository
```bash
git clone [https://github.com/kerolosibrahim315-collab/automated-data-analysis-platform.git](https://github.com/kerolosibrahim315-collab/automated-data-analysis-platform.git)
cd automated-data-analysis-platform
```

### 2. Create and activate a virtual environment (recommended)
```bash
python -m venv .venv
```

- **Windows (Git Bash):**
  ```bash
  source .venv/Scripts/activate
  ```
- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit app
```bash
streamlit run app.py
```

The app will open automatically in your browser (usually at `http://localhost:8501`).

---

## Example Test Case (Stack Overflow Developer Survey)

The platform was tested end-to-end using a Stack Overflow Developer Survey dataset (**8,847 rows**, **24 columns** after initial cleaning):

- **Missing Values & Outliers:** Cleaned with median imputation and IQR handling (**0 missing cells** remaining).
- **Label Encoding:** Applied to 8 categorical columns (`Age`, `Education`, `OrgSize`, `AISelect`, `AIDaily`, `AISentiment`, `AITrust`, `AIWorkCurrentlyUse`), adding 8 encoded columns (`24 → 32`).
- **One-Hot Encoding:** Applied to `Industry` and `Employment` with `drop_first` enabled and a max unique limit of `25` (`32 → 57` columns). High-cardinality columns (`Country`, `Role`) were automatically skipped.
- **Feature Scaling:** Applied `StandardScaler` to the 5 numeric columns (`WorkExp`, `YearsCode`, `JobSat`, `Compensation`, `ConvertedCompYearly`), producing the final **8,847 × 62** dataset.
- **Notable Data Quality Findings:**
  - `WorkExp` and `YearsCode` showed a strong positive correlation (`0.7756`).
  - `WorkExp` vs. `ConvertedCompYearly` showed a higher Spearman correlation (`0.2469`) than Pearson (`0.2131`), reflecting a non-linear/skewed salary relationship.
  - Unexpected string values (`-3`, `5`, `42`, `150`, `999`) were spotted inside the categorical `Age` column during encoding inspection.
  - Multi-value semicolon-separated responses in `AIWorkCurrentlyUse` produced high unique combinations when label-encoded directly.

> **Note:** The application is fully generic and works with any new CSV or Excel dataset without modifying the code.

---

## Tech Stack

- **Python**
- **Streamlit** (Web UI)
- **Pandas & NumPy** (Data manipulation & statistics)
- **Scikit-learn** (Encoding & scaling)
- **Interactive plotting & PDF reporting libraries** (listed in `requirements.txt`)

---

## Author

- **Kerolos Ibrahim** — [@kerolosibrahim315-collab](https://github.com/kerolosibrahim315-collab)
