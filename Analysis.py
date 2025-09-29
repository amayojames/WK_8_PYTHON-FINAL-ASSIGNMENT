# ================================================
# Python Frameworks Assignment Solution
# ================================================
# Author: Amayo James
# File: Analysis.py
# ================================================

# Part 1: Data Loading and Basic Exploration
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re

# 1. Load the data
df = pd.read_csv("metadatacopy.csv")

# Examine first few rows
print("\n--- First 5 Rows ---")
print(df.head())

# 2. Basic exploration
print("\n--- Dataset Dimensions ---")
print(df.shape)

print("\n--- Data Types ---")
print(df.dtypes)

print("\n--- Missing Values ---")
print(df.isnull().sum())

print("\n--- Basic Stats ---")
print(df.describe())

# ==================================================
# Part 2: Data Cleaning and Preparation
# ==================================================

# 3. Handle missing data
# Identify columns with many missing values (>50%)
missing_frac = df.isnull().mean()
high_missing_cols = missing_frac[missing_frac > 0.5].index
print("\nColumns with >50% missing:", list(high_missing_cols))

# Example handling: drop high-missing columns
df_clean = df.drop(columns=high_missing_cols)

# Fill missing abstracts with empty string
if "abstract" in df_clean.columns:
    df_clean["abstract"] = df_clean["abstract"].fillna("")

# 4. Prepare data for analysis
if "publish_time" in df_clean.columns:
    df_clean["publish_time"] = pd.to_datetime(df_clean["publish_time"], errors="coerce")
    df_clean["publish_year"] = df_clean["publish_time"].dt.year

# New column: abstract word count
if "abstract" in df_clean.columns:
    df_clean["abstract_word_count"] = df_clean["abstract"].apply(lambda x: len(str(x).split()))

print("\n--- Cleaned Dataset Preview ---")
print(df_clean.head())

# ==================================================
# Part 3: Data Analysis and Visualization
# ==================================================

# 5. Basic analysis

# Count papers by year
if "publish_year" in df_clean.columns:
    papers_per_year = df_clean["publish_year"].value_counts().sort_index()
    print("\n--- Papers per Year ---")
    print(papers_per_year)

# Top journals
if "journal" in df_clean.columns:
    top_journals = df_clean["journal"].value_counts().head(10)
    print("\n--- Top Journals ---")
    print(top_journals)

# Frequent words in titles
def tokenize(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return [t for t in text.split() if len(t) > 2]

all_tokens = []
if "title" in df_clean.columns:
    for t in df_clean["title"].dropna():
        all_tokens.extend(tokenize(t))

title_word_counts = Counter(all_tokens)
print("\n--- Most Frequent Title Words ---")
print(title_word_counts.most_common(15))

# 6. Visualizations
# Publications over time
if "publish_year" in df_clean.columns:
    plt.figure(figsize=(8,4))
    papers_per_year.plot(kind="line", marker="o")
    plt.title("Number of Publications Over Time")
    plt.xlabel("Year")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()

# Top journals
if "journal" in df_clean.columns:
    plt.figure(figsize=(8,4))
    top_journals.plot(kind="bar")
    plt.title("Top Publishing Journals")
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

# Word cloud
from wordcloud import WordCloud
if all_tokens:
    text_blob = " ".join(all_tokens)
    wc = WordCloud(width=800, height=400, background_color="white").generate(text_blob)
    plt.figure(figsize=(10,5))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title("Word Cloud of Paper Titles")
    plt.show()

# Distribution by source_x
if "source_x" in df_clean.columns:
    plt.figure(figsize=(6,4))
    df_clean["source_x"].value_counts().plot(kind="pie", autopct="%1.0f%%")
    plt.title("Distribution of Papers by Source")
    plt.ylabel("")
    plt.show()