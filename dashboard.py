# dashboard.py
# Minimal Streamlit UI that reuses your existing analyzer code in app.py
# Local only; no logins needed. Run with: streamlit run dashboard.py

import io
import glob
import pathlib
import json
import pandas as pd
import streamlit as st

# Import your analyzer (app.py) as a module.
# Make sure this dashboard.py sits next to app.py in the project root.
import app as analyzer


# ---------- Small helpers ----------

def _read_text_from_upload(uploaded_file) -> str:
    if uploaded_file is None:
        return ""
    # Streamlit file_uploader gives a BytesIO-like object
    b = uploaded_file.read()
    try:
        return b.decode("utf-8", errors="ignore")
    except Exception:
        return b.decode("latin-1", errors="ignore")


def _read_text_from_path(path_str: str) -> str:
    if not path_str:
        return ""
    p = pathlib.Path(path_str)
    if not p.exists():
        return ""
    return p.read_text(encoding="utf-8", errors="ignore")


def _compute_analysis(text: str, topn: int, do_ner: bool, topics_k: int, topic_terms: int):
    """Run the same pipeline your CLI uses, but in-memory for the dashboard."""
    analyzer.ensure_nltk_data()

    tokens = analyzer.preprocess(text)
    keywords = analyzer.top_keywords(tokens, topn)
    scores = analyzer.sentiment(text)
    summary = analyzer.narrative_summary(keywords, scores, total_tokens=len(tokens))

    results = {
        "tokens": tokens,
        "keywords": keywords,
        "scores": scores,
        "summary": summary,
        "entities": None,
        "topics": None,
        "topic_labels": None,
    }

    # Optional NER
    if do_ner:
        results["entities"] = analyzer.extract_entities_spacy(text)

    # Optional topics (TF-IDF + KMeans)
    if topics_k and topics_k > 0:
        docs = analyzer._docs_from_text_lines(text)
        topic_result = analyzer.run_topics(docs, k=topics_k, top_terms=topic_terms)
        if topic_result:
            results["topics"] = topic_result["topics"]
            results["topic_labels"] = topic_result["labels"]

    return results


# ---------- Streamlit UI ----------

st.set_page_config(page_title="News Analyzer Dashboard", layout="wide")
st.title("📰 News Analyzer — Dashboard")

with st.sidebar:
    st.header("Inputs & Options")

    # Choose source
    source_mode = st.radio(
        "Choose input source",
        options=["Upload file", "Pick from data/aggregate", "Paste text"],
        index=1,
    )

    uploaded = None
    picked_path = ""
    pasted_text = ""

    if source_mode == "Upload file":
        uploaded = st.file_uploader("Upload a UTF-8 text file", type=["txt"])
    elif source_mode == "Pick from data/aggregate":
        candidates = sorted(glob.glob("data/aggregate/*.txt"))
        picked_path = st.selectbox("Select a file", options=[""] + candidates, index=0)
    else:
        pasted_text = st.text_area("Paste text to analyze", height=180)

    st.markdown("---")
    topn = st.slider("Top-N Keywords", min_value=5, max_value=30, value=15, step=1)
    do_ner = st.checkbox("Extract Entities (spaCy NER)", value=False)
    with st.expander("Topic Modeling (optional)"):
        topics_k = st.number_input("Number of clusters (K)", min_value=0, max_value=20, value=0, step=1,
                                   help="0 disables topic modeling; try 3–8 for small corpora.")
        topic_terms = st.slider("Top terms per topic", min_value=5, max_value=20, value=10, step=1)

    st.markdown("---")
    run_btn = st.button("Run Analysis")


# Resolve the input text based on the user’s choice
text = ""
if source_mode == "Upload file" and uploaded:
    text = _read_text_from_upload(uploaded)
elif source_mode == "Pick from data/aggregate" and picked_path:
    text = _read_text_from_path(picked_path)
elif source_mode == "Paste text" and pasted_text.strip():
    text = pasted_text.strip()

# Guidance if nothing provided
if not text and not run_btn:
    st.info("👈 Choose an input source in the sidebar, then click **Run Analysis**.")
elif run_btn and not text:
    st.warning("Please provide some text (upload a file, pick one, or paste text).")

# When user clicks Run
if run_btn and text:
    with st.spinner("Analyzing…"):
        results = _compute_analysis(text, topn, do_ner, topics_k, topic_terms)

    # --- Summary ---
    st.subheader("Summary")
    st.write(results["summary"])

    # --- Sentiment ---
    st.subheader("Sentiment (VADER)")
    s = results["scores"]
    sent_df = pd.DataFrame(
        [
            {"metric": "positive", "value": s.get("pos", 0.0)},
            {"metric": "neutral", "value": s.get("neu", 0.0)},
            {"metric": "negative", "value": s.get("neg", 0.0)},
            {"metric": "compound", "value": s.get("compound", 0.0)},
        ]
    )
    st.dataframe(sent_df, use_container_width=True)

    # --- Top keywords ---
    st.subheader("Top Keywords")
    kw = results["keywords"]
    if kw:
        kw_df = pd.DataFrame(kw, columns=["word", "count"])
        st.dataframe(kw_df, use_container_width=True)

        # Bar chart (matplotlib)
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(kw_df["word"], kw_df["count"])
        ax.set_title("Top Keywords")
        ax.set_xlabel("word")
        ax.set_ylabel("count")
        plt.xticks(rotation=45, ha="right")
        st.pyplot(fig)

        # Download as CSV
        csv_buf = io.StringIO()
        kw_df.to_csv(csv_buf, index=False)
        st.download_button(
            "⬇ Download Keywords CSV",
            data=csv_buf.getvalue(),
            file_name="keywords.csv",
            mime="text/csv",
        )
    else:
        st.write("_No keywords found_")

    # --- Word cloud (optional, uses your cleaning tokens) ---
    st.subheader("Word Cloud")
    try:
        from wordcloud import WordCloud
        if results["tokens"]:
            wc = WordCloud(width=800, height=320, background_color="white").generate(
                " ".join(results["tokens"])
            )
            fig2, ax2 = plt.subplots(figsize=(8, 3.5))
            ax2.imshow(wc, interpolation="bilinear")
            ax2.axis("off")
            st.pyplot(fig2)
        else:
            st.write("_No tokens to render a word cloud._")
    except Exception as e:
        st.info("Install `wordcloud` to see the word cloud (pip install wordcloud).")

    # --- Entities (spaCy) ---
    if do_ner:
        st.subheader("Top Entities")
        ents = results.get("entities") or []
        if ents:
            ents_df = pd.DataFrame(ents, columns=["entity", "label", "count"])
            st.dataframe(ents_df, use_container_width=True)
            # Download CSV
            buf = io.StringIO()
            ents_df.to_csv(buf, index=False)
            st.download_button(
                "⬇ Download Entities CSV",
                data=buf.getvalue(),
                file_name="entities.csv",
                mime="text/csv",
            )
        else:
            st.write("_No entities found (or spaCy not installed/model missing)._")

    # --- Topic Modeling ---
    if topics_k and topics_k > 0:
        st.subheader("Topics (TF-IDF + KMeans)")
        topics = results.get("topics") or []
        if topics:
            topics_df = pd.DataFrame(
                [
                    {"topic": t["topic"], "doc_count": t["doc_count"], "top_terms": ", ".join(t["top_terms"])}
                    for t in topics
                ]
            )
            st.dataframe(topics_df, use_container_width=True)

            # Download CSV
            tbuf = io.StringIO()
            topics_df.to_csv(tbuf, index=False)
            st.download_button(
                "⬇ Download Topics CSV",
                data=tbuf.getvalue(),
                file_name="topics.csv",
                mime="text/csv",
            )
        else:
            st.write("_No topics available (insufficient docs or scikit-learn missing)._")

    # --- JSON summary download (handy take-away) ---
    st.subheader("Download Results as JSON")
    payload = {
        "summary": results["summary"],
        "sentiment": results["scores"],
        "keywords": [{"word": w, "count": int(c)} for (w, c) in (results["keywords"] or [])],
    }
    if do_ner:
        payload["entities"] = [
            {"entity": e, "label": lab, "count": int(cnt)} for (e, lab, cnt) in (results.get("entities") or [])
        ]
    if topics_k and results.get("topics"):
        payload["topics"] = results["topics"]

    jbuf = io.StringIO()
    json.dump(payload, jbuf, ensure_ascii=False, indent=2)
    st.download_button(
        "⬇ Download JSON",
        data=jbuf.getvalue(),
        file_name="analysis.json",
        mime="application/json",
    )

st.caption("Local dashboard using your News Analyzer. No account required. 🚀")
