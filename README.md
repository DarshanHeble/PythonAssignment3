# 📝 Smart Student Feedback Analyzer

A real-time Streamlit application that analyzes student feedback using Natural Language Processing (NLP). Built as part of **Python Assignment 3 – CHRIST University**.

## Features

- **Real-time Sentiment Analysis** – Classifies feedback as Positive, Neutral, or Negative using TextBlob NLP.
- **Word Cloud Generation** – Visual representation of the most frequent words in feedback.
- **Keyword Extraction** – Identifies top keywords with frequency bar charts.
- **Interactive Dashboard** – Pie charts, histograms, scatter plots, and gauge indicators.
- **CSV Upload** – Batch-analyze feedback from a CSV file.
- **Sample Data Demo** – Try the app instantly with built-in sample data.
- **Download Results** – Export analysis results as CSV.

## Tech Stack

| Library | Purpose |
|-----------|-------------------------------|
| Streamlit | Web application framework |
| TextBlob | Sentiment analysis (NLP) |
| WordCloud | Word cloud visualization |
| Matplotlib| Rendering word clouds |
| Plotly | Interactive charts |
| Pandas | Data manipulation |

## How It Works

1. **Input** – Enter feedback manually, upload a CSV, or use sample data.
2. **Processing** – Each feedback entry is analyzed using TextBlob which computes:
   - **Polarity** (−1 to +1): How positive or negative the text is.
   - **Subjectivity** (0 to 1): How opinion-based vs factual the text is.
3. **Classification** – Based on polarity thresholds:
   - Polarity > 0.1 → **Positive** 😊
   - Polarity < −0.1 → **Negative** 😟
   - Otherwise → **Neutral** 😐
4. **Visualization** – Results displayed via charts, word clouds, and tables.

## Setup & Run

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd PythonAssignment3

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download TextBlob corpora (one-time)
python -m textblob.download_corpora

# 4. Run the application
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

## Project Structure

```
PythonAssignment3/
├── app.py                  # Main Streamlit application
├── sample_feedback.csv     # Sample student feedback data
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

## Screenshots

Run the app and navigate through the three modes:
- **Type/Paste Feedback** – Enter text and get instant analysis.
- **Upload CSV** – Upload your own feedback dataset.
- **Sample Data Demo** – One-click demo with 25 sample entries.

## Deployment

Deploy on [Streamlit Community Cloud](https://streamlit.io/cloud):
1. Push code to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io).
3. Connect your GitHub repo and select `app.py`.
4. Click **Deploy**.

---

*CHRIST University – Python Assignment 3*
