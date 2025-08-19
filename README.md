# 📰 News Analyzer (Python + NLTK)

Fetch news from Google News RSS or other RSS feeds, **clean** the text, and **analyze**:
- **Top keywords** (frequency)
- **Sentiment** (VADER) + **natural-language summary**
- **Entities** (spaCy NER) + **Sentiment by Entity**
- **Topics** (TF-IDF + KMeans clustering, with word clouds)
- **Trends** (daily CSV/XLSX + chart) and **Alerts**
- **Visuals** (bar chart + word cloud)
- **Reports** (polished PDF)

This project is lightweight, reproducible, and designed for Windows + VS Code, but works on macOS/Linux too.  
*(Updated to include PDF, Alerts, Compare mode, Entity Sentiment, Topics, Trend XLSX, and smarter fetch naming.)*

---

## ✨ Features

- **Ingest**: Google News and general RSS via `feedparser`
- **Cleaning**: HTML/entity cleanup at **fetch time** and **analyze time**
- **Analysis**:
  - NLTK pipeline (tokenize → stopwords → lemmatize → frequency)
  - VADER sentiment + a clear **summary sentence**
  - **spaCy NER** for Top Entities
  - **Sentiment by Entity** (avg VADER per entity across sentences)
  - **Topic modeling** (TF-IDF + KMeans) + per-topic word clouds
- **Trends & Alerts**:
  - Append to **daily trend CSV**; auto-plot **trend PNG** and **export XLSX** with chart
  - **Alerts** section: sudden sentiment moves, regime changes, lead keyword flips
- **Outputs**:
  - CSV/JSON, PNG charts, **PDF report** (single or **compare** mode)
- **Dashboard**:
  - Minimal **Streamlit** dashboard (`dashboard.py`) — local, no logins

---

## ✅ Requirements

- **Python 3.13** (recommended)  
  *(You can keep a separate 3.11 venv if you previously tested other scrapers.)*
- PowerShell / Terminal
- VS Code (optional)

> Install system Python 3.13 from https://www.python.org. Windows can have multiple versions side-by-side.

---

## ⚡ Quickstart (Python 3.13)

```powershell
# 1) Create & activate a venv on Python 3.13
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2) Install dependencies
pip install -r requirements.txt

# (If you’ll use NER / Entity Sentiment)
pip install spacy
python -m spacy download en_core_web_sm

# (If you’ll use Topics)
pip install scikit-learn

# 3) Fetch news (Google News query)
python fetch_news.py --query "stock market" --limit 300 --out-stem data/Stock_Market

# 4) Analyze results (single topic)
python app.py --file data/Stock_Market.txt ^
  --plot both --save charts/ --csv reports/ --json out/ ^
  --trend --plot-trend --trend-xlsx data/trends/sentiment_trend.xlsx ^
  --alerts --ner --entity-sentiment --pdf out/

```

## 🔎 Fetching News

You can fetch via query (Google News) or one/more RSS feeds:

# Google News query (auto-cleans and saves)
python fetch_news.py --query "Air Canada" --limit 200 --out-stem data/Air_Canada

# Multiple RSS feeds
python fetch_news.py ^
  --feed https://rss.cnn.com/rss/edition.rss ^
  --feed https://feeds.bbci.co.uk/news/rss.xml ^
  --limit 200 --since-days 7 --out-stem data/World_News


Output naming helpers:

--out FILE.txt — explicit output file

--out-stem data/Air_Canada → writes data/Air_Canada.txt and data/Air_Canada.jsonl

--name-from-query — slugifies the query → data/<slug>.txt and .jsonl

## 🧪 Analysis Modes
Single topic
python app.py --file data/Air_Canada.txt ^
  --plot both --save charts/ --csv reports/ --json out/ ^
  --trend --plot-trend --trend-xlsx data/trends/sentiment_trend.xlsx ^
  --alerts --ner --entity-sentiment --topics 5 --topic-terms 10 --pdf out/


NER CSV (if --ner): reports/entities_YYYY-MM-DD.csv

Entity Sentiment CSV (if --entity-sentiment): reports/entity_sentiment_YYYY-MM-DD.csv

Topics CSV (if --topics): reports/topics_YYYY-MM-DD.csv

Trend files:

CSV: data/trends/sentiment_trend.csv

PNG: charts/trend_sentiment.png (or path from --trend-chart)

XLSX: data/trends/sentiment_trend.xlsx

PDF: out/report_YYYY-MM-DD.pdf

Compare two topics
# Example: Air Canada vs WestJet
python fetch_news.py --query "Air Canada" --limit 200 --out-stem data/Air_Canada
python fetch_news.py --query "WestJet"    --limit 200 --out-stem data/WestJet

python app.py --compare data/Air_Canada.txt data/WestJet.txt ^
  --labels "Air Canada" "WestJet" ^
  --ner --entity-sentiment --pdf out/compare.pdf


Compare PDF includes: side-by-side Sentiment, Top Keywords, Top Entities, Entity Sentiment, and summaries

Per-side CSVs (if --ner and/or --entity-sentiment):

reports/entities_<LABEL>_YYYY-MM-DD.csv

reports/entity_sentiment_<LABEL>_YYYY-MM-DD.csv

## 📊 Outputs at a Glance
Output Type	File / Folder Path	Description
Top keywords (CSV)	reports/keywords_YYYY-MM-DD.csv	Frequency of most common cleaned tokens
Sentiment (CSV)	reports/sentiment_YYYY-MM-DD.csv	Positive/Neutral/Negative/Compound scores
Entities (CSV)	reports/entities_YYYY-MM-DD.csv	Top entities w/ counts (single topic)
Entity Sentiment (CSV)	reports/entity_sentiment_YYYY-MM-DD.csv	Avg sentence-level sentiment per entity
Topics (CSV)	reports/topics_YYYY-MM-DD.csv	Topic #, doc count, top terms
Visualizations	charts/bar_*.png, charts/cloud_*.png	Bar chart + word cloud
Topic Word Clouds	charts/topics/topic_#_YYYY-MM-DD.png	Word clouds per cluster
Clean text corpus	data/<NAME>.txt or data/aggregate/news_YYYY-MM-DD.txt	Preprocessed text used by analyzer
Raw + cleaned items	data/<NAME>.jsonl or data/raw/news_YYYY-MM-DD.jsonl	Each item w/ raw + cleaned text
Trend data	data/trends/sentiment_trend.csv / .xlsx	Daily sentiment, top3 keywords, Excel chart
Trend chart	charts/trend_sentiment.png	Line chart of compound sentiment
Full JSON report	out/results_YYYY-MM-DD.json	Keywords, sentiment, metadata, summary
PDF report	out/report_YYYY-MM-DD.pdf	Polished PDF (or out/compare.pdf in compare mode)

## 🖥 Optional: Local Dashboard (no logins)
pip install streamlit
streamlit run dashboard.py


Choose input (upload/pick/paste), toggle NER, Topics, and view charts/tables interactively

Download CSV/JSON directly from the browser

## 🗂 Project Layout
news-analyzer/
├─ app.py                # Analyzer: keywords, sentiment, NER, entity sentiment, topics, trends, PDF, alerts, compare
├─ fetch_news.py         # Fetches & cleans Google News / RSS; supports --out / --out-stem / --name-from-query
├─ dashboard.py          # (optional) Streamlit dashboard for local interactive analysis
├─ requirements.txt      # Runtime dependencies
├─ requirements_dev.txt  # (optional) Dev tools (pytest, black, ruff, etc.)
├─ README.md             # This file
├─ User_Guide.txt        # Step-by-step guide for end users
├─ LICENSE               # Project license (MIT)
├─ .gitignore            # Ignore venv, caches, and generated outputs
│
├─ data/                 # Generated data (ignored by git)
│  ├─ raw/               # Raw JSONL items
│  ├─ aggregate/         # Clean text files for analyzer
│  └─ trends/            # sentiment_trend.csv / .xlsx
├─ charts/               # PNG charts (bar/wordcloud/trend)
├─ reports/              # CSV reports (keywords/sentiment/entities/entity_sentiment/topics)
└─ out/                  # JSON and PDF outputs

## 📖 User Guide

For a detailed, step-by-step walkthrough (setup, fetching, analyzing, interpreting results, cleaning up, and migration notes), please see User_Guide.txt included in this project.
