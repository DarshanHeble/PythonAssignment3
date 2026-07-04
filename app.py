"""
Smart Student Feedback Analyzer
================================
A Streamlit application that analyzes student feedback using
Natural Language Processing (NLP) techniques.

Features:
- Real-time sentiment analysis (Positive / Negative / Neutral)
- Word cloud generation from feedback text
- Keyword extraction and frequency analysis
- Batch analysis via CSV upload
- Interactive dashboard with charts

Libraries Used:
- Streamlit   : Web application framework
- TextBlob    : Sentiment analysis (NLP)
- WordCloud   : Word cloud visualization
- Matplotlib  : Plotting word clouds
- Plotly       : Interactive charts
- Pandas      : Data handling

Author : Darshan
Course : Python Assignment 3 – CHRIST University
"""

import streamlit as st
import pandas as pd
from textblob import TextBlob
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter
import re
import os

# ──────────────────────────────────────────────
# Page configuration
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Student Feedback Analyzer",
    page_icon="📝",
    layout="wide",
)

# ──────────────────────────────────────────────
# Helper functions
# ──────────────────────────────────────────────

# Common English stop-words to filter out of analysis
STOP_WORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
    "your", "yours", "yourself", "yourselves", "he", "him", "his",
    "himself", "she", "her", "hers", "herself", "it", "its", "itself",
    "they", "them", "their", "theirs", "themselves", "what", "which",
    "who", "whom", "this", "that", "these", "those", "am", "is", "are",
    "was", "were", "be", "been", "being", "have", "has", "had", "having",
    "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
    "or", "because", "as", "until", "while", "of", "at", "by", "for",
    "with", "about", "against", "between", "through", "during", "before",
    "after", "above", "below", "to", "from", "up", "down", "in", "out",
    "on", "off", "over", "under", "again", "further", "then", "once",
    "here", "there", "when", "where", "why", "how", "all", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "s", "t",
    "can", "will", "just", "don", "should", "now", "also", "would",
    "could", "really", "much", "get", "got", "even", "lot", "like",
    "well", "still", "one", "many", "make", "made", "go", "going",
}


def clean_text(text: str) -> str:
    """Remove special characters, numbers and extra spaces."""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_sentiment(text: str) -> tuple:
    """
    Return (label, polarity, subjectivity) for a piece of text.

    TextBlob assigns a polarity score between -1 (most negative) and
    +1 (most positive).  We classify:
        polarity >  0.1  → Positive
        polarity < -0.1  → Negative
        otherwise         → Neutral
    """
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity

    if polarity > 0.1:
        label = "Positive 😊"
    elif polarity < -0.1:
        label = "Negative 😟"
    else:
        label = "Neutral 😐"

    return label, round(polarity, 3), round(subjectivity, 3)


def extract_keywords(text: str, top_n: int = 15) -> list:
    """Return the top-N most frequent meaningful words."""
    words = clean_text(text).split()
    filtered = [w for w in words if w not in STOP_WORDS and len(w) > 2]
    return Counter(filtered).most_common(top_n)


def generate_wordcloud(text: str):
    """Generate and return a matplotlib figure containing a word cloud."""
    cleaned = clean_text(text)
    if not cleaned.strip():
        return None
    wc = WordCloud(
        width=800,
        height=400,
        background_color="white",
        colormap="viridis",
        stopwords=STOP_WORDS,
        max_words=100,
    ).generate(cleaned)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    plt.tight_layout()
    return fig


def analyze_dataframe(df: pd.DataFrame, text_column: str) -> pd.DataFrame:
    """Add sentiment columns to a DataFrame."""
    results = df[text_column].astype(str).apply(
        lambda t: pd.Series(get_sentiment(t), index=["Sentiment", "Polarity", "Subjectivity"])
    )
    return pd.concat([df, results], axis=1)


# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
st.sidebar.title("📝 Feedback Analyzer")
st.sidebar.markdown("---")
mode = st.sidebar.radio(
    "Choose Input Mode",
    ["✍️ Type / Paste Feedback", "📂 Upload CSV File", "📄 Sample Data Demo"],
)
st.sidebar.markdown("---")
st.sidebar.info(
    "**How it works**\n\n"
    "1. Enter or upload student feedback.\n"
    "2. The app analyzes sentiment using *TextBlob* NLP.\n"
    "3. View word clouds, keyword charts, and statistics."
)

# ──────────────────────────────────────────────
# Main content
# ──────────────────────────────────────────────
st.title("🎓 Smart Student Feedback Analyzer")
st.caption("Analyze student feedback in real-time using Natural Language Processing")
st.markdown("---")

# ─── Mode 1: Manual text input ───────────────
if mode == "✍️ Type / Paste Feedback":
    st.subheader("Enter Student Feedback")
    feedback_text = st.text_area(
        "Type or paste one or more feedback entries (one per line):",
        height=200,
        placeholder="e.g.  The professor explains concepts very clearly and the labs are helpful.",
    )

    if st.button("🔍 Analyze Feedback", type="primary"):
        if not feedback_text.strip():
            st.warning("Please enter some feedback text first.")
        else:
            lines = [l.strip() for l in feedback_text.strip().split("\n") if l.strip()]
            st.markdown("---")

            # --- Per-line results ---
            st.subheader("📊 Analysis Results")
            records = []
            for line in lines:
                label, pol, subj = get_sentiment(line)
                records.append({
                    "Feedback": line,
                    "Sentiment": label,
                    "Polarity": pol,
                    "Subjectivity": subj,
                })

            result_df = pd.DataFrame(records)
            st.dataframe(result_df, use_container_width=True, hide_index=True)

            # --- Summary metrics ---
            col1, col2, col3 = st.columns(3)
            pos_count = sum(1 for r in records if "Positive" in r["Sentiment"])
            neg_count = sum(1 for r in records if "Negative" in r["Sentiment"])
            neu_count = sum(1 for r in records if "Neutral" in r["Sentiment"])
            col1.metric("Positive", pos_count, delta=None)
            col2.metric("Neutral", neu_count, delta=None)
            col3.metric("Negative", neg_count, delta=None)

            # --- Sentiment pie chart ---
            st.subheader("📈 Sentiment Distribution")
            pie_df = pd.DataFrame({
                "Sentiment": ["Positive", "Neutral", "Negative"],
                "Count": [pos_count, neu_count, neg_count],
            })
            fig_pie = px.pie(
                pie_df, names="Sentiment", values="Count",
                color="Sentiment",
                color_discrete_map={
                    "Positive": "#2ecc71",
                    "Neutral": "#f1c40f",
                    "Negative": "#e74c3c",
                },
                hole=0.4,
            )
            st.plotly_chart(fig_pie, use_container_width=True)

            # --- Word Cloud ---
            st.subheader("☁️ Word Cloud")
            all_text = " ".join(lines)
            wc_fig = generate_wordcloud(all_text)
            if wc_fig:
                st.pyplot(wc_fig)

            # --- Top keywords bar chart ---
            st.subheader("🔑 Top Keywords")
            keywords = extract_keywords(all_text)
            if keywords:
                kw_df = pd.DataFrame(keywords, columns=["Keyword", "Frequency"])
                fig_bar = px.bar(
                    kw_df, x="Keyword", y="Frequency",
                    color="Frequency",
                    color_continuous_scale="teal",
                )
                st.plotly_chart(fig_bar, use_container_width=True)

# ─── Mode 2: CSV upload ──────────────────────
elif mode == "📂 Upload CSV File":
    st.subheader("Upload a CSV File")
    st.markdown(
        "Upload a CSV file containing a column of student feedback. "
        "The app will analyze each row."
    )
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("**Preview of uploaded data:**")
        st.dataframe(df.head(), use_container_width=True)

        text_col = st.selectbox("Select the column containing feedback text:", df.columns)

        if st.button("🔍 Analyze CSV", type="primary"):
            with st.spinner("Analyzing feedback..."):
                result_df = analyze_dataframe(df, text_col)

            st.markdown("---")
            st.subheader("📊 Analysis Results")
            st.dataframe(result_df, use_container_width=True, hide_index=True)

            # --- Metrics ---
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Entries", len(result_df))
            pos = result_df["Sentiment"].str.contains("Positive").sum()
            neg = result_df["Sentiment"].str.contains("Negative").sum()
            neu = result_df["Sentiment"].str.contains("Neutral").sum()
            col2.metric("Positive", int(pos))
            col3.metric("Neutral", int(neu))
            col4.metric("Negative", int(neg))

            # --- Charts side-by-side ---
            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                st.subheader("📈 Sentiment Distribution")
                pie_df = pd.DataFrame({
                    "Sentiment": ["Positive", "Neutral", "Negative"],
                    "Count": [int(pos), int(neu), int(neg)],
                })
                fig_pie = px.pie(
                    pie_df, names="Sentiment", values="Count",
                    color="Sentiment",
                    color_discrete_map={
                        "Positive": "#2ecc71",
                        "Neutral": "#f1c40f",
                        "Negative": "#e74c3c",
                    },
                    hole=0.4,
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            with chart_col2:
                st.subheader("📉 Polarity Distribution")
                fig_hist = px.histogram(
                    result_df, x="Polarity", nbins=20,
                    color_discrete_sequence=["#3498db"],
                )
                fig_hist.update_layout(bargap=0.1)
                st.plotly_chart(fig_hist, use_container_width=True)

            # --- Word Cloud ---
            st.subheader("☁️ Word Cloud")
            all_text = " ".join(result_df[text_col].astype(str).tolist())
            wc_fig = generate_wordcloud(all_text)
            if wc_fig:
                st.pyplot(wc_fig)

            # --- Top Keywords ---
            st.subheader("🔑 Top Keywords")
            keywords = extract_keywords(all_text)
            if keywords:
                kw_df = pd.DataFrame(keywords, columns=["Keyword", "Frequency"])
                fig_bar = px.bar(
                    kw_df, x="Keyword", y="Frequency",
                    color="Frequency",
                    color_continuous_scale="teal",
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            # --- Download button ---
            csv_data = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Results as CSV",
                data=csv_data,
                file_name="feedback_analysis_results.csv",
                mime="text/csv",
            )

# ─── Mode 3: Sample data demo ────────────────
elif mode == "📄 Sample Data Demo":
    st.subheader("Sample Data Demo")
    st.markdown("Click below to run the analyzer on built-in sample student feedback data.")

    # Load sample data
    sample_path = os.path.join(os.path.dirname(__file__), "sample_feedback.csv")
    if not os.path.exists(sample_path):
        st.error("Sample data file not found. Please ensure `sample_feedback.csv` is in the project folder.")
    else:
        sample_df = pd.read_csv(sample_path)
        st.write("**Sample Feedback Data:**")
        st.dataframe(sample_df, use_container_width=True, hide_index=True)

        if st.button("🔍 Analyze Sample Data", type="primary"):
            with st.spinner("Analyzing sample feedback..."):
                result_df = analyze_dataframe(sample_df, "Feedback")

            st.markdown("---")
            st.subheader("📊 Analysis Results")
            st.dataframe(result_df, use_container_width=True, hide_index=True)

            # --- Metrics ---
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Entries", len(result_df))
            pos = result_df["Sentiment"].str.contains("Positive").sum()
            neg = result_df["Sentiment"].str.contains("Negative").sum()
            neu = result_df["Sentiment"].str.contains("Neutral").sum()
            col2.metric("Positive", int(pos))
            col3.metric("Neutral", int(neu))
            col4.metric("Negative", int(neg))

            # --- Average polarity gauge ---
            avg_polarity = result_df["Polarity"].mean()
            st.subheader("🎯 Overall Sentiment Score")
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=avg_polarity,
                title={"text": "Average Polarity"},
                gauge={
                    "axis": {"range": [-1, 1]},
                    "bar": {"color": "#3498db"},
                    "steps": [
                        {"range": [-1, -0.1], "color": "#fadbd8"},
                        {"range": [-0.1, 0.1], "color": "#fef9e7"},
                        {"range": [0.1, 1], "color": "#d5f5e3"},
                    ],
                },
            ))
            st.plotly_chart(fig_gauge, use_container_width=True)

            # --- Charts ---
            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                st.subheader("📈 Sentiment Distribution")
                pie_df = pd.DataFrame({
                    "Sentiment": ["Positive", "Neutral", "Negative"],
                    "Count": [int(pos), int(neu), int(neg)],
                })
                fig_pie = px.pie(
                    pie_df, names="Sentiment", values="Count",
                    color="Sentiment",
                    color_discrete_map={
                        "Positive": "#2ecc71",
                        "Neutral": "#f1c40f",
                        "Negative": "#e74c3c",
                    },
                    hole=0.4,
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            with chart_col2:
                st.subheader("📉 Polarity Distribution")
                fig_hist = px.histogram(
                    result_df, x="Polarity", nbins=20,
                    color_discrete_sequence=["#3498db"],
                )
                fig_hist.update_layout(bargap=0.1)
                st.plotly_chart(fig_hist, use_container_width=True)

            # --- Subjectivity vs Polarity scatter ---
            st.subheader("🔬 Polarity vs Subjectivity")
            fig_scatter = px.scatter(
                result_df, x="Polarity", y="Subjectivity",
                color="Sentiment",
                color_discrete_map={
                    "Positive 😊": "#2ecc71",
                    "Neutral 😐": "#f1c40f",
                    "Negative 😟": "#e74c3c",
                },
                hover_data=["Feedback"],
                size_max=10,
            )
            fig_scatter.update_layout(xaxis_title="Polarity", yaxis_title="Subjectivity")
            st.plotly_chart(fig_scatter, use_container_width=True)

            # --- Word Cloud ---
            st.subheader("☁️ Word Cloud")
            all_text = " ".join(result_df["Feedback"].astype(str).tolist())
            wc_fig = generate_wordcloud(all_text)
            if wc_fig:
                st.pyplot(wc_fig)

            # --- Top Keywords ---
            st.subheader("🔑 Top Keywords")
            keywords = extract_keywords(all_text)
            if keywords:
                kw_df = pd.DataFrame(keywords, columns=["Keyword", "Frequency"])
                fig_bar = px.bar(
                    kw_df, x="Keyword", y="Frequency",
                    color="Frequency",
                    color_continuous_scale="teal",
                )
                st.plotly_chart(fig_bar, use_container_width=True)

# ──────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:gray;'>"
    "Smart Student Feedback Analyzer &mdash; CHRIST University &mdash; Python Assignment 3"
    "</div>",
    unsafe_allow_html=True,
)
