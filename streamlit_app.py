import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

st.set_page_config(page_title="COVID-19 Metadata Explorer", layout="wide")
st.title("COVID-19 Metadata Explorer")
st.write("This app explores COVID-19 research metadata from metadatacopy.csv.")

@st.cache_data
def load_data():
    df = pd.read_csv("metadatacopy.csv")
    # Convert dates
    if "publish_time" in df.columns:
        df["publish_time"] = pd.to_datetime(df["publish_time"], errors="coerce")
        df["publish_year"] = df["publish_time"].dt.year
    return df

df = load_data()

# Sidebar filters
st.sidebar.header("Filters")
if "publish_year" in df.columns:
    years = sorted(df["publish_year"].dropna().unique())
    year = st.sidebar.selectbox("Select year", options=["All"] + years)
else:
    year = "All"

if "journal" in df.columns:
    journal = st.sidebar.selectbox("Select journal", options=["All"] + sorted(df["journal"].dropna().unique()))
else:
    journal = "All"

# Apply filters
filtered = df.copy()
if year != "All" and "publish_year" in filtered.columns:
    filtered = filtered[filtered["publish_year"] == year]
if journal != "All" and "journal" in filtered.columns:
    filtered = filtered[filtered["journal"] == journal]

# Show summary
st.subheader("Dataset Preview")
st.dataframe(filtered.head(20))

st.subheader("Publications per Year")
if "publish_year" in filtered.columns:
    st.line_chart(filtered["publish_year"].value_counts().sort_index())

st.subheader("Top Journals")
if "journal" in filtered.columns:
    st.bar_chart(filtered["journal"].value_counts().head(10))

st.subheader("Word Cloud of Titles")
if "title" in filtered.columns:
    text_blob = " ".join(filtered["title"].dropna().astype(str))
    wc = WordCloud(width=800, height=400, background_color="white").generate(text_blob)
    st.image(wc.to_array(), use_column_width=True)