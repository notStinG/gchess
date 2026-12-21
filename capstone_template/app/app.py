import duckdb
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CDA Capstone Dashboard", layout="wide")

st.title("[Team Name]: [Project Title]")
st.caption("Built with DuckDB + Streamlit | Certified Data Analyst (CDA) Capstone")

# ---------------------------------------------------------------------------
# 1. Load Clean Parquet Data
# ---------------------------------------------------------------------------
DATA_PATH = "data/processed/capstone_clean.parquet"

@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    con = duckdb.connect()
    return con.execute(f"SELECT * FROM read_parquet('{path}')").df()

try:
    df = load_data(DATA_PATH)
except Exception as e:
    st.error(f"Could not load {DATA_PATH}. Run sql/01 -> 02 -> 03 first. Details: {e}")
    st.stop()

# ---------------------------------------------------------------------------
# 2. Sidebar Filters
# ---------------------------------------------------------------------------
st.sidebar.header("Filters")
# TODO: Replace with a real categorical column from your dataset
# selected_cat = st.sidebar.multiselect("Select Category", df["category"].dropna().unique())
# if selected_cat:
#     df = df[df["category"].isin(selected_cat)]

# ---------------------------------------------------------------------------
# 3. KPI Row
# ---------------------------------------------------------------------------
col1, col2, col3 = st.columns(3)
col1.metric("Total Clean Records", f"{len(df):,}")
col2.metric("Total Columns", f"{df.shape[1]}")
col3.metric("Missing Values", f"{int(df.isna().sum().sum()):,}")

st.divider()

# ---------------------------------------------------------------------------
# 4. Charts & Findings
# ---------------------------------------------------------------------------
st.subheader("Key Finding 1: [Replace With Action Title]")
# TODO: Add your bar chart / line chart here
# st.bar_chart(df["category"].value_counts().head(10))

st.subheader("Sample Filtered Data")
st.dataframe(df.head(20), use_container_width=True)
