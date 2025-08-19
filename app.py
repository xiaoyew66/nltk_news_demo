import argparse
import pathlib
import csv
import json
import re
import html
from typing import List, Tuple, Optional, Dict, Any
from datetime import datetime
from collections import Counter, defaultdict

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.probability import FreqDist
from nltk.sentiment import SentimentIntensityAnalyzer

# HTML parsing
from bs4 import BeautifulSoup

from typing import Optional, TYPE_CHECKING
if TYPE_CHECKING:
    import spacy
    
# ---- global date override (set in main via --date) ----
_DATE_OVERRIDE: Optional[str] = None  # "YYYY-MM-DD" or None

# ---- date helper ----
def _today_str() -> str:
    """Return effective date string (YYYY-MM-DD). Uses --date if provided, else local today."""
    global _DATE_OVERRIDE
    if _DATE_OVERRIDE:
        return _DATE_OVERRIDE
    return datetime.now().strftime("%Y-%m-%d")  # local time

# Ensure required NLTK resources are available (download on first run)
def ensure_nltk_data() -> None:
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),  # Needed in newer NLTK
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("sentiment/vader_lexicon", "vader_lexicon"),
    ]
    for res_path, res_name in resources:
        try:
            nltk.data.find(res_path)
        except LookupError:
            nltk.download(res_name, quiet=True)

def read_text(file_path: pathlib.Path | None, inline_text: str | None) -> str:
    if inline_text:
        return inline_text
    if file_path is None:
        file_path = pathlib.Path(__file__).parent / "data" / "example.txt"
    return file_path.read_text(encoding="utf-8")

# -------- cleaning helpers --------

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)

EXTRA_STOPWORDS = {
    "nbsp", "amp", "lt", "gt", "quot", "apos",
    "http", "https", "com", "www",
    "p", "br", "div", "span", "font",
    "news", "today", "update", "latest",
    "yahoo", "finance", "reuters", "ap", "cnn", "bbc",
}

def clean_html_to_text(raw: str) -> str:
    if not raw:
        return ""
    text = html.unescape(raw)
    soup = BeautifulSoup(text, "lxml")
    text = soup.get_text(separator=" ")
    text = _URL_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def preprocess(text: str) -> List[str]:
    text = clean_html_to_text(text)
    tokens = word_tokenize(text)
    tokens = [t.lower() for t in tokens if t.isalpha() and len(t) >= 3]
    stop = set(stopwords.words("english"))
    stop.update(EXTRA_STOPWORDS)
    tokens = [t for t in tokens if t not in stop]
    lemmatizer = WordNetLemmatizer()
    lemmas = [lemmatizer.lemmatize(t) for t in tokens]
    return lemmas

def top_keywords(tokens: List[str], n: int = 15) -> List[Tuple[str, int]]:
    fd = FreqDist(tokens)
    return fd.most_common(n)

def sentiment(text: str) -> dict:
    sia = SentimentIntensityAnalyzer()
    return sia.polarity_scores(clean_html_to_text(text))

# -------- natural-language summary --------

def _sentiment_label(compound: float, pos: float, neg: float) -> str:
    if compound >= 0.05:
        return "positive"
    if compound <= -0.05:
        return "negative"
    if abs(pos - neg) > 0.1:
        return "slightly positive" if pos > neg else "slightly negative"
    return "neutral"

def narrative_summary(keywords: List[Tuple[str, int]], scores: dict, total_tokens: int) -> str:
    if keywords:
        tops = [w for w, _ in keywords[:3]]
        tops_phrase = ", ".join(tops)
    else:
        tops_phrase = "no clear recurring terms"

    label = _sentiment_label(scores.get("compound", 0.0), scores.get("pos", 0.0), scores.get("neg", 0.0))
    compound = scores.get("compound", 0.0)

    if total_tokens >= 2000:
        coverage_note = "based on a large sample"
    elif total_tokens >= 500:
        coverage_note = "based on a moderate sample"
    elif total_tokens > 0:
        coverage_note = "based on a small sample"
    else:
        coverage_note = "with no analyzable content"

    return (
        f"Coverage focused on {tops_phrase}; overall sentiment was {label} "
        f"(compound {compound:.2f}) {coverage_note}."
    )

# ---------- Path helpers (date-stamping by default) ----------

def _resolve_save_paths(save_arg: Optional[str], kind: str, multi: bool) -> Optional[pathlib.Path]:
    if save_arg is None:
        return None
    ds = _today_str()
    target = pathlib.Path(save_arg)
    if target.suffix.lower() == ".png":
        return target.with_name(f"{target.stem}-{kind}.png") if multi else target
    if not target.suffix:
        if not target.exists() or target.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            return target / f"{kind}_{ds}.png"
        return target.with_name(f"{target.name}_{ds}.png")
    return target.with_name(f"{target.stem}-{kind}_{ds}.png")

def _resolve_csv_paths(csv_arg: Optional[str], kind: str, multi: bool) -> Optional[pathlib.Path]:
    if csv_arg is None:
        return None
    ds = _today_str()
    target = pathlib.Path(csv_arg)
    if target.suffix.lower() == ".csv":
        return target.with_name(f"{target.stem}-{kind}.csv") if multi else target
    if not target.suffix:
        if not target.exists() or target.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            return target / f"{kind}_{ds}.csv"
        return target.with_name(f"{target.name}_{ds}.csv")
    return target.with_name(f"{target.stem}-{kind}_{ds}.csv")

def _resolve_json_path(json_arg: Optional[str]) -> Optional[pathlib.Path]:
    if json_arg is None:
        return None
    ds = _today_str()
    target = pathlib.Path(json_arg)
    if target.suffix.lower() == ".json":
        return target
    if not target.suffix:
        if not target.exists() or target.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            return target / f"results_{ds}.json"
        return target.with_name(f"{target.name}_{ds}.json")
    return target.with_name(f"{target.stem}_{ds}.json")

def _resolve_pdf_path(pdf_arg: Optional[str]) -> pathlib.Path:
    ds = _today_str()
    if pdf_arg is None or pdf_arg.strip() == "":
        base = pathlib.Path("out")
        base.mkdir(parents=True, exist_ok=True)
        return base / f"report_{ds}.pdf"
    p = pathlib.Path(pdf_arg)
    if p.suffix.lower() == ".pdf":
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    if not p.suffix:
        if not p.exists() or p.is_dir():
            p.mkdir(parents=True, exist_ok=True)
            return p / f"report_{ds}.pdf"
        return p.with_name(f"{p.name}_{ds}.pdf")
    return p.with_name(f"{p.stem}_{ds}.pdf")

# ---------- Visualization ----------

def plot_bar(keywords: List[Tuple[str, int]], save_path: Optional[pathlib.Path], no_show: bool) -> Optional[pathlib.Path]:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("⚠ matplotlib not installed. Run: pip install matplotlib")
        return None
    if not keywords:
        print("⚠ No keywords to plot.")
        return None
    words, counts = zip(*keywords)
    plt.figure(figsize=(10, 6))
    plt.bar(words, counts)
    plt.title("Top Keywords")
    plt.xticks(rotation=45)
    plt.xlabel("Word")
    plt.ylabel("Frequency")
    plt.tight_layout()
    out = None
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"💾 Saved bar chart to: {save_path}")
        out = save_path
    if not no_show:
        import matplotlib.pyplot as plt  # ensure same plt
        plt.show()
    plt.close()
    return out

def plot_wordcloud(tokens: List[str], save_path: Optional[pathlib.Path], no_show: bool) -> Optional[pathlib.Path]:
    try:
        import matplotlib.pyplot as plt
        from wordcloud import WordCloud
    except ImportError:
        print("⚠ wordcloud (and/or matplotlib) not installed. Run: pip install wordcloud matplotlib")
        return None
    if not tokens:
        print("⚠ No tokens to visualize.")
        return None
    wc = WordCloud(width=800, height=400, background_color="white").generate(" ".join(tokens))
    plt.figure(figsize=(10, 6))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title("Word Cloud")
    plt.tight_layout()
    out = None
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"💾 Saved word cloud to: {save_path}")
        out = save_path
    if not no_show:
        import matplotlib.pyplot as plt  # ensure same plt
        plt.show()
    plt.close()
    return out

# ---------- Trend helpers ----------

def append_trend_row(trend_csv: pathlib.Path, date_str: str, source: str, scores: dict, top3: List[str]) -> None:
    trend_csv.parent.mkdir(parents=True, exist_ok=True)
    file_exists = trend_csv.exists()
    with trend_csv.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not file_exists:
            w.writerow(["date", "source", "pos", "neu", "neg", "compound", "top1", "top2", "top3"])
        row = [
            date_str, source,
            f"{scores.get('pos',0):.4f}",
            f"{scores.get('neu',0):.4f}",
            f"{scores.get('neg',0):.4f}",
            f"{scores.get('compound',0):.4f}",
            top3[0] if len(top3) > 0 else "",
            top3[1] if len(top3) > 1 else "",
            top3[2] if len(top3) > 2 else "",
        ]
        w.writerow(row)
    print(f"💾 Appended trend row to: {trend_csv}")

def plot_trend(trend_csv: pathlib.Path, out_path: Optional[pathlib.Path], no_show: bool) -> Optional[pathlib.Path]:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("⚠ matplotlib not installed. Run: pip install matplotlib")
        return None
    if not trend_csv.exists():
        print(f"⚠ Trend CSV not found: {trend_csv}")
        return None

    dates, compounds = [], []
    with trend_csv.open("r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            dates.append(row["date"])
            try:
                compounds.append(float(row["compound"]))
            except Exception:
                compounds.append(0.0)

    if not dates:
        print("⚠ No data in trend CSV.")
        return None

    plt.figure(figsize=(10, 5))
    plt.plot(dates, compounds, marker="o")
    plt.title("Sentiment Trend (Compound)")
    plt.xlabel("Date")
    plt.ylabel("Compound")
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if out_path is None:
        default_dir = pathlib.Path("charts")
        default_dir.mkdir(parents=True, exist_ok=True)
        out = default_dir / "trend_sentiment.png"
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out = out_path

    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"💾 Saved trend chart to: {out}")
    if not no_show:
        import matplotlib.pyplot as plt  # ensure same plt
        plt.show()
    plt.close()
    return out

def load_recent_trend_rows(trend_csv: pathlib.Path, last_n: int = 7) -> List[dict]:
    """Return the most recent N rows from the trend CSV, sorted by date asc."""
    if not trend_csv or not trend_csv.exists():
        return []
    rows = []
    with trend_csv.open("r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(row)
    rows.sort(key=lambda r: r.get("date",""))
    return rows[-last_n:] if last_n and last_n > 0 else rows

def _load_all_trend_rows(trend_csv: pathlib.Path) -> List[dict]:
    if not trend_csv or not trend_csv.exists():
        return []
    with trend_csv.open("r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        rows = list(r)
    rows.sort(key=lambda r: r.get("date",""))
    return rows

def _compute_alerts(trend_csv: pathlib.Path, today: str) -> List[str]:
    """Compare today's row vs yesterday's and emit alert messages."""
    rows = _load_all_trend_rows(trend_csv)
    if len(rows) < 2:
        return []
    # Use the two most recent rows; if the last row isn't today's, we still compare last vs previous.
    curr = rows[-1]
    prev = rows[-2]
    alerts: List[str] = []
    try:
        c_curr = float(curr.get("compound", "0") or 0)
        c_prev = float(prev.get("compound", "0") or 0)
    except ValueError:
        c_curr = c_prev = 0.0
    delta = c_curr - c_prev

    # Sharp movement
    if delta >= 0.20:
        alerts.append(f"Sentiment rose sharply: compound {c_prev:.2f} → {c_curr:.2f} (Δ +{delta:.2f}).")
    elif delta <= -0.20:
        alerts.append(f"⚠ Sentiment dropped sharply: compound {c_prev:.2f} → {c_curr:.2f} (Δ {delta:.2f}).")

    # Regime change across neutral
    if c_prev < -0.05 <= c_curr:
        alerts.append("Shifted from negative to neutral/positive.")
    elif c_prev > 0.05 >= c_curr:
        alerts.append("Shifted from positive to neutral/negative.")

    # Lead keyword change
    t1_prev = (prev.get("top1") or "").strip()
    t1_curr = (curr.get("top1") or "").strip()
    if t1_prev and t1_curr and t1_prev.lower() != t1_curr.lower():
        alerts.append(f"Lead keyword changed: “{t1_prev}” → “{t1_curr}”.")

    return alerts

# ---------- CSV & JSON export ----------

def export_csv_keywords(keywords: List[Tuple[str, int]], path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["word", "count"])
        for w, c in keywords:
            writer.writerow([w, c])
    print(f"💾 Saved keywords CSV to: {path}")

def export_csv_sentiment(scores: dict, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k in ("pos", "neu", "neg", "compound"):
            writer.writerow([k, scores.get(k, "")])
    print(f"💾 Saved sentiment CSV to: {path}")

def export_json_combined(keywords: List[Tuple[str, int]], scores: dict, out_path: pathlib.Path, meta: dict, summary: Optional[str] = None) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "keywords": [{"word": w, "count": c} for (w, c) in keywords],
        "sentiment": scores,
        "meta": meta,
    }
    if summary is not None:
        payload["summary"] = summary
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"💾 Saved JSON to: {out_path}")

# ---------- NER helpers ----------

WANTED_LABELS = ("ORG", "PERSON", "GPE", "LOC", "PRODUCT", "NORP", "EVENT")

def extract_entities_spacy(text: str) -> List[Tuple[str, str, int]]:
    """Return list of (entity_text, label, count) sorted by count desc."""
    try:
        import spacy
    except ImportError:
        print("⚠ spaCy not installed. Run: pip install spacy && python -m spacy download en_core_web_sm")
        return []

    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        print("⚠ spaCy model 'en_core_web_sm' not installed. Run: python -m spacy download en_core_web_sm")
        return []

    clean = clean_html_to_text(text)
    doc = nlp(clean)

    counts: Counter[Tuple[str, str]] = Counter()
    for ent in doc.ents:
        if ent.label_ in WANTED_LABELS:
            etext = re.sub(r"\s+", " ", ent.text.strip())
            if etext:
                counts[(etext, ent.label_)] += 1

    rows = [ (etext, label, cnt) for (etext, label), cnt in counts.most_common() ]
    return rows

def export_entities_csv(rows: List[Tuple[str, str, int]], path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["entity", "label", "count"])
        for etext, label, cnt in rows:
            w.writerow([etext, label, cnt])
    print(f"💾 Saved entities CSV to: {path}")

def top_entities_for_table(rows: List[Tuple[str, str, int]], limit: int = 12) -> List[Tuple[str, str, int]]:
    return rows[:limit]

def _slug(s: str) -> str:
    s = re.sub(r"[^\w\-]+", "_", s, flags=re.UNICODE)
    return re.sub(r"_+", "_", s).strip("_")

# ---------- Entity Sentiment (NEW) ----------

_SPACY_NLP = None  # cached model

def _get_spacy() -> Optional["spacy.language.Language"]:
    global _SPACY_NLP
    try:
        import spacy
    except ImportError:
        print("⚠ spaCy not installed. Run: pip install spacy && python -m spacy download en_core_web_sm")
        return None
    if _SPACY_NLP is not None:
        return _SPACY_NLP
    try:
        _SPACY_NLP = spacy.load("en_core_web_sm")
        return _SPACY_NLP
    except OSError:
        print("⚠ spaCy model 'en_core_web_sm' not installed. Run: python -m spacy download en_core_web_sm")
        return None

def compute_entity_sentiment(text: str, min_mentions: int = 2) -> List[Tuple[str, str, int, float]]:
    """
    For each entity (ORG/PERSON/GPE/etc.), average the VADER *sentence-level* compound score
    over sentences in which the entity appears.

    Returns list of tuples: (entity_text, label, mentions, avg_compound) sorted by mentions desc.
    """
    nlp = _get_spacy()
    if nlp is None:
        return []
    sia = SentimentIntensityAnalyzer()

    clean = clean_html_to_text(text)
    doc = nlp(clean)

    # Collect sentence strings and entity spans per sentence
    sent_scores: List[float] = []
    sent_entities: List[List[Tuple[str, str]]] = []
    for sent in doc.sents:
        stext = sent.text.strip()
        if not stext:
            continue
        sc = sia.polarity_scores(stext)["compound"]
        sent_scores.append(sc)
        ents_here: List[Tuple[str, str]] = []
        for ent in sent.ents:
            if ent.label_ in WANTED_LABELS:
                et = re.sub(r"\s+", " ", ent.text.strip())
                if et:
                    ents_here.append((et, ent.label_))
        sent_entities.append(ents_here)

    # Aggregate per entity
    sums: Dict[Tuple[str, str], float] = defaultdict(float)
    counts: Dict[Tuple[str, str], int] = defaultdict(int)
    for i, ents in enumerate(sent_entities):
        sc = sent_scores[i]
        # de-duplicate multiple mentions of the same entity in the same sentence
        for et, lab in set(ents):
            key = (et, lab)
            sums[key] += sc
            counts[key] += 1

    rows: List[Tuple[str, str, int, float]] = []
    for (et, lab), cnt in counts.items():
        if cnt >= min_mentions:
            avg = sums[(et, lab)] / cnt if cnt else 0.0
            rows.append((et, lab, cnt, avg))

    # Sort by mentions desc, then by |avg| desc
    rows.sort(key=lambda r: (r[2], abs(r[3])), reverse=True)
    return rows

def export_entity_sentiment_csv(rows: List[Tuple[str, str, int, float]], path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["entity", "label", "mentions", "avg_compound"])
        for et, lab, cnt, avg in rows:
            w.writerow([et, lab, cnt, f"{avg:.4f}"])
    print(f"💾 Saved entity-sentiment CSV to: {path}")

# ---------- Topic modeling (TF-IDF + KMeans) ----------

def ensure_sklearn() -> bool:
    try:
        import sklearn  # noqa: F401
        return True
    except Exception:
        print("⚠ scikit-learn not installed. Run: pip install scikit-learn")
        return False

def _docs_from_text_lines(text: str) -> List[str]:
    docs = []
    for line in text.splitlines():
        line = clean_html_to_text(line.strip())
        if len(line.split()) >= 4:
            docs.append(line)
    return docs

def run_topics(docs: List[str], k: int, top_terms: int) -> Dict[str, Any]:
    if not ensure_sklearn():
        return {}
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import KMeans

    if not docs:
        print("⚠ No documents available for topic modeling.")
        return {}

    k = max(1, min(k, len(docs)))
    vectorizer = TfidfVectorizer(
        max_df=0.85,
        min_df=2,
        stop_words="english",
        ngram_range=(1, 2)
    )
    X = vectorizer.fit_transform(docs)
    if X.shape[0] < k:
        k = X.shape[0]

    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X)

    feature_names = vectorizer.get_feature_names_out()
    topics = []
    centers = km.cluster_centers_
    for t in range(k):
        order = centers[t].argsort()[::-1]
        terms = [feature_names[i] for i in order[:top_terms]]
        count = int((labels == t).sum())
        topics.append({"topic": t, "top_terms": terms, "doc_count": count})

    return {"topics": topics, "labels": labels.tolist(), "terms": feature_names.tolist()}

def export_topics_csv(topics: List[Dict[str, Any]], csv_path: pathlib.Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["topic", "doc_count", "top_terms"])
        for t in topics:
            w.writerow([t["topic"], t["doc_count"], ", ".join(t["top_terms"])])
    print(f"💾 Saved topics CSV to: {csv_path}")

def save_topic_wordclouds(docs: List[str], labels: List[int], k: int, out_dir: pathlib.Path, no_show: bool) -> List[pathlib.Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = _today_str()
    paths: List[pathlib.Path] = []
    for t in range(k):
        cluster_docs = [docs[i] for i, lab in enumerate(labels) if lab == t]
        if not cluster_docs:
            paths.append(None)
            continue
        tokens = preprocess(" ".join(cluster_docs))
        out_path = out_dir / f"topic_{t}_{ds}.png"
        plot_wordcloud(tokens, out_path, no_show=True)
        paths.append(out_path)
    return paths

# ---------- PDF export (single-topic) ----------

def export_pdf_report(pdf_path: pathlib.Path,
                      keywords: List[Tuple[str, int]],
                      scores: dict,
                      summary_text: str,
                      meta: dict,
                      bar_img: Optional[pathlib.Path],
                      cloud_img: Optional[pathlib.Path],
                      trend_rows: Optional[List[dict]] = None,
                      trend_img: Optional[pathlib.Path] = None,
                      entities_rows: Optional[List[Tuple[str, str, int]]] = None,
                      topics_rows: Optional[List[Dict[str, Any]]] = None,
                      topic_clouds: Optional[List[Optional[pathlib.Path]]] = None,
                      alerts: Optional[List[str]] = None,
                      entity_sent_rows: Optional[List[Tuple[str, str, int, float]]] = None) -> None:
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak, ListFlowable, ListItem
        from reportlab.lib import colors
    except ImportError:
        print("⚠ reportlab not installed. Run: pip install reportlab")
        return

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    story = []

    # Title
    story.append(Paragraph("News Analysis Report", styles["Title"]))
    story.append(Spacer(1, 12))

    # Meta line
    meta_line = f"Source: {meta.get('source','')} &nbsp;&nbsp;|&nbsp;&nbsp; Top-N: {meta.get('topn','')}"
    if meta.get("topics_k"):
        meta_line += f" &nbsp;&nbsp;|&nbsp;&nbsp; Topics: {meta['topics_k']}"
    story.append(Paragraph(meta_line, styles["BodyText"]))
    story.append(Spacer(1, 8))

    # Alerts (if any)
    if alerts:
        story.append(Paragraph("<b>Alerts</b>", styles["Heading2"]))
        items = [ListItem(Paragraph(a, styles["BodyText"])) for a in alerts]
        story.append(ListFlowable(items, bulletType="bullet"))
        story.append(Spacer(1, 10))

    # Summary
    story.append(Paragraph("<b>Summary</b>", styles["Heading2"]))
    story.append(Paragraph(summary_text, styles["BodyText"]))
    story.append(Spacer(1, 12))

    # Sentiment table
    sent_rows = [["Sentiment", "Score"],
                 ["Positive", f"{scores.get('pos',0):.2f}"],
                 ["Neutral", f"{scores.get('neu',0):.2f}"],
                 ["Negative", f"{scores.get('neg',0):.2f}"],
                 ["Compound", f"{scores.get('compound',0):.2f}"]]
    table = Table(sent_rows, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.lightgrey),
        ("GRID", (0,0), (-1,-1), 0.5, colors.black),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("ALIGN", (1,1), (-1,-1), "RIGHT"),
    ]))
    story.append(table)
    story.append(Spacer(1, 12))

    # Top keywords table (top 10)
    kw_rows = [["Word", "Count"]] + [[w, str(c)] for (w,c) in keywords[:10]]
    kw_table = Table(kw_rows, hAlign="LEFT")
    kw_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.lightgrey),
        ("GRID", (0,0), (-1,-1), 0.5, colors.black),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("ALIGN", (1,1), (-1,-1), "RIGHT"),
    ]))
    story.append(Paragraph("<b>Top Keywords</b>", styles["Heading2"]))
    story.append(kw_table)
    story.append(Spacer(1, 12))

    # Charts
    if bar_img and bar_img.exists():
        story.append(Paragraph("Bar Chart", styles["Heading2"]))
        story.append(Image(str(bar_img), width=400, height=240))
        story.append(Spacer(1, 12))
    if cloud_img and cloud_img.exists():
        story.append(Paragraph("Word Cloud", styles["Heading2"]))
        story.append(Image(str(cloud_img), width=400, height=240))
        story.append(Spacer(1, 12))

    # -------- Top Entities section (if provided) --------
    if entities_rows:
        story.append(Paragraph("Top Entities", styles["Heading2"]))
        top_rows = [["Entity", "Label", "Count"]] + [
            [etext, label, str(cnt)] for (etext, label, cnt) in top_entities_for_table(entities_rows, limit=12)
        ]
        ent_table = Table(top_rows, hAlign="LEFT")
        ent_table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.lightgrey),
            ("GRID", (0,0), (-1,-1), 0.5, colors.black),
            ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
            ("ALIGN", (2,1), (2,-1), "RIGHT"),
        ]))
        story.append(ent_table)
        story.append(Spacer(1, 12))

    # -------- Entity Sentiment section (if provided) --------
    if entity_sent_rows:
        story.append(Paragraph("Entity Sentiment (avg. compound by entity)", styles["Heading2"]))
        es_rows = [["Entity", "Label", "Mentions", "Avg Compound"]]
        for et, lab, cnt, avg in entity_sent_rows[:12]:
            es_rows.append([et, lab, str(cnt), f"{avg:.2f}"])
        es_table = Table(es_rows, hAlign="LEFT")
        es_table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.lightgrey),
            ("GRID", (0,0), (-1,-1), 0.5, colors.black),
            ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
            ("ALIGN", (2,1), (3, -1), "RIGHT"),
        ]))
        story.append(es_table)
        story.append(Spacer(1, 12))

    # -------- Topic Modeling section (if provided) --------
    if topics_rows:
        story.append(Paragraph("Topic Modeling (TF-IDF + KMeans)", styles["Heading2"]))
        t_rows = [["Topic", "Doc Count", "Top Terms"]]
        for t in topics_rows:
            t_rows.append([str(t["topic"]), str(t["doc_count"]), ", ".join(t["top_terms"])])
        t_table = Table(t_rows, hAlign="LEFT", colWidths=[50, 80, 360])
        t_table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.lightgrey),
            ("GRID", (0,0), (-1,-1), 0.5, colors.black),
            ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
            ("VALIGN", (0,0), (-1,-1), "TOP"),
        ]))
        story.append(t_table)
        story.append(Spacer(1, 10))

        # Grid of topic word clouds (if any)
        if topic_clouds and any(topic_clouds):
            from reportlab.platypus import Spacer as RLSpacer
            story.append(Paragraph("Topic Word Clouds", styles["Heading3"]))
            row = []
            count_in_row = 0
            for p in topic_clouds:
                if p and isinstance(p, pathlib.Path) and p.exists():
                    row.append(Image(str(p), width=250, height=160))
                else:
                    row.append(RLSpacer(250, 160))
                count_in_row += 1
                if count_in_row == 2:
                    story.append(Table([row], colWidths=[260, 260]))
                    story.append(Spacer(1, 6))
                    row, count_in_row = [], 0
            if row:
                story.append(Table([row], colWidths=[260, 260][:len(row)]))
                story.append(Spacer(1, 6))

    # -------- Trend overview page (if provided) --------
    if trend_rows:
        story.append(PageBreak())
        story.append(Paragraph("Trend Overview", styles["Heading2"]))
        story.append(Spacer(1, 8))

        tr_head = ["Date", "Compound", "Top1", "Top2", "Top3"]
        tr_body = []
        for r in trend_rows:
            tr_body.append([
                r.get("date",""),
                f"{float(r.get('compound','0') or 0):.2f}",
                r.get("top1",""),
                r.get("top2",""),
                r.get("top3",""),
            ])
        tr_table = Table([tr_head] + tr_body, hAlign="LEFT")
        tr_table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.lightgrey),
            ("GRID", (0,0), (-1,-1), 0.5, colors.black),
            ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
            ("ALIGN", (1,1), (-1,-1), "CENTER"),
        ]))
        story.append(tr_table)
        story.append(Spacer(1, 12))

        if trend_img and trend_img.exists():
            story.append(Paragraph("Compound Sentiment Over Time", styles["Heading3"]))
            story.append(Image(str(trend_img), width=420, height=260))
            story.append(Spacer(1, 12))

    story.append(Paragraph("Generated automatically by the News Analyzer (Python + NLTK).", styles["BodyText"]))

    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4)
    doc.build(story)
    print(f"💾 Saved PDF report to: {pdf_path}")

# ---------- PDF export (compare mode) ----------

def export_pdf_report_compare(pdf_path: pathlib.Path,
                              A: Dict[str, Any],
                              B: Dict[str, Any],
                              labels: Tuple[str, str],
                              meta: dict) -> None:
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
        from reportlab.lib import colors
    except ImportError:
        print("⚠ reportlab not installed. Run: pip install reportlab")
        return

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("Comparative News Analysis", styles["Title"]))
    story.append(Spacer(1, 8))
    story.append(Paragraph(f"{labels[0]} <b>vs</b> {labels[1]}", styles["Heading2"]))
    story.append(Spacer(1, 6))

    cA, cB = A["scores"].get("compound", 0.0), B["scores"].get("compound", 0.0)
    verdict = "Tie"
    if cA > cB + 0.01:
        verdict = f"{labels[0]} ahead (compound {cA:.2f} vs {cB:.2f})"
    elif cB > cA + 0.01:
        verdict = f"{labels[1]} ahead (compound {cB:.2f} vs {cA:.2f})"
    else:
        verdict = f"Roughly even (compound {cA:.2f} vs {cB:.2f})"
    story.append(Paragraph(f"<b>Who’s ahead:</b> {verdict}", styles["BodyText"]))
    story.append(Spacer(1, 10))

    sent_head = ["", labels[0], labels[1]]
    sent_rows = [
        ["Positive", f"{A['scores'].get('pos',0):.2f}", f"{B['scores'].get('pos',0):.2f}"],
        ["Neutral",  f"{A['scores'].get('neu',0):.2f}", f"{B['scores'].get('neu',0):.2f}"],
        ["Negative", f"{A['scores'].get('neg',0):.2f}", f"{B['scores'].get('neg',0):.2f}"],
        ["Compound", f"{A['scores'].get('compound',0):.2f}", f"{B['scores'].get('compound',0):.2f}"],
    ]
    table = Table([sent_head] + sent_rows, hAlign="LEFT", colWidths=[90, 120, 120])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.lightgrey),
        ("GRID", (0,0), (-1,-1), 0.5, colors.black),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("ALIGN", (1,1), (-1,-1), "RIGHT"),
    ]))
    story.append(Paragraph("<b>Sentiment</b>", styles["Heading3"]))
    story.append(table)
    story.append(Spacer(1, 12))

    def kw_table(kw):
        rows = [["Word", "Count"]] + [[w, str(c)] for (w, c) in kw[:8]]
        t = Table(rows, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.lightgrey),
            ("GRID", (0,0), (-1,-1), 0.5, colors.black),
            ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
            ("ALIGN", (1,1), (-1,-1), "RIGHT"),
        ]))
        return t

    story.append(Paragraph("<b>Top Keywords</b>", styles["Heading3"]))
    kw_side = Table([[kw_table(A["keywords"]), kw_table(B["keywords"])]],
                    colWidths=[260, 260])
    kw_side.setStyle(TableStyle([("VALIGN", (0,0), (-1,-1), "TOP")]))
    story.append(kw_side)
    story.append(Spacer(1, 12))

    def maybe_img(p: Optional[pathlib.Path], w, h):
        if p and p.exists():
            return Image(str(p), width=w, height=h)
        return Spacer(1, h)

    story.append(Paragraph("<b>Bar Charts</b>", styles["Heading3"]))
    story.append(Table([[maybe_img(A["bar_img"], 250, 160), maybe_img(B["bar_img"], 250, 160)]],
                       colWidths=[260, 260]))
    story.append(Spacer(1, 8))

    story.append(Paragraph("<b>Word Clouds</b>", styles["Heading3"]))
    story.append(Table([[maybe_img(A["cloud_img"], 250, 160), maybe_img(B["cloud_img"], 250, 160)]],
                       colWidths=[260, 260]))
    story.append(Spacer(1, 12))

    def ent_table(ent_rows):
        rows = [["Entity", "Label", "Count"]] + [
            [etext, label, str(cnt)] for (etext, label, cnt) in (ent_rows[:12] if ent_rows else [])
        ]
        t = Table(rows, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.lightgrey),
            ("GRID", (0,0), (-1,-1), 0.5, colors.black),
            ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
            ("ALIGN", (2,1), (2,-1), "RIGHT"),
        ]))
        return t

    if ("entities" in A and A["entities"]) or ("entities" in B and B["entities"]):
        story.append(Paragraph("<b>Top Entities</b>", styles["Heading3"]))
        ents_side = Table([[ent_table(A.get("entities", [])), ent_table(B.get("entities", []))]],
                          colWidths=[260, 260])
        ents_side.setStyle(TableStyle([("VALIGN", (0,0), (-1,-1), "TOP")]))
        story.append(ents_side)
        story.append(Spacer(1, 12))

    # -------- NEW: Entity Sentiment side-by-side --------
    def ent_sent_table(rows):
        head = [["Entity", "Label", "Mentions", "Avg Compound"]]
        body = [[et, lab, str(cnt), f"{avg:.2f}"] for (et, lab, cnt, avg) in (rows[:12] if rows else [])]
        t = Table(head + body, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.lightgrey),
            ("GRID", (0,0), (-1,-1), 0.5, colors.black),
            ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
            ("ALIGN", (2,1), (3,-1), "RIGHT"),
        ]))
        return t

    if ("entity_sent" in A and A["entity_sent"]) or ("entity_sent" in B and B["entity_sent"]):
        story.append(Paragraph("<b>Entity Sentiment</b>", styles["Heading3"]))
        es_side = Table([[ent_sent_table(A.get("entity_sent", [])), ent_sent_table(B.get("entity_sent", []))]],
                        colWidths=[260, 260])
        es_side.setStyle(TableStyle([("VALIGN", (0,0), (-1,-1), "TOP")]))
        story.append(es_side)
        story.append(Spacer(1, 12))

    story.append(Paragraph("<b>Summaries</b>", styles["Heading3"]))
    story.append(Paragraph(f"<b>{labels[0]}:</b> {A['summary']}", styles["BodyText"]))
    story.append(Spacer(1, 4))
    story.append(Paragraph(f"<b>{labels[1]}:</b> {B['summary']}", styles["BodyText"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph("Generated automatically by the News Analyzer (Python + NLTK).", styles["BodyText"]))

    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4)
    doc.build(story)
    print(f"💾 Saved comparative PDF report to: {pdf_path}")

# ---------- Trend XLSX export (already discussed) ----------

def export_trend_xlsx(trend_csv: pathlib.Path, xlsx_path: pathlib.Path) -> None:
    """Export the trend CSV to Excel with a line chart of compound sentiment."""
    if not trend_csv.exists():
        print(f"⚠ Trend CSV not found: {trend_csv}")
        return
    try:
        import openpyxl
        from openpyxl import Workbook
        from openpyxl.chart import LineChart, Reference
    except ImportError:
        print("⚠ openpyxl not installed. Run: pip install openpyxl")
        return

    rows = []
    with trend_csv.open("r", encoding="utf-8") as f:
        r = csv.reader(f)
        rows = list(r)

    if not rows:
        print(f"⚠ No data in trend CSV: {trend_csv}")
        return

    wb = Workbook()
    ws = wb.active
    ws.title = "Trend"
    for row in rows:
        ws.append(row)

    chart = LineChart()
    chart.title = "Sentiment Trend (Compound)"
    chart.y_axis.title = "Compound"
    chart.x_axis.title = "Date"

    data_ref = Reference(ws, min_col=6, min_row=1, max_row=len(rows), max_col=6)
    cats_ref = Reference(ws, min_col=1, min_row=2, max_row=len(rows))
    chart.add_data(data_ref, titles_from_data=True)
    chart.set_categories(cats_ref)
    ws.add_chart(chart, "H2")

    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(xlsx_path))
    print(f"💾 Saved trend Excel with chart to: {xlsx_path}")

# ---------- Analysis runner ----------

def run_analysis(source_text: str, label: str, topn: int,
                 out_dir: pathlib.Path, no_show: bool) -> Dict[str, Any]:
    tokens = preprocess(source_text)
    keywords = top_keywords(tokens, topn)
    scores = sentiment(source_text)
    summary = narrative_summary(keywords, scores, total_tokens=len(tokens))

    out_dir.mkdir(parents=True, exist_ok=True)
    ds = _today_str()
    bar_path = out_dir / f"bar_{label}_{ds}.png"
    cloud_path = out_dir / f"cloud_{label}_{ds}.png"
    plot_bar(keywords, bar_path, no_show=True)
    plot_wordcloud(tokens, cloud_path, no_show=True)

    print(f"\n[{label}] Top Keywords:")
    for i, (w, c) in enumerate(keywords[:15], 1):
        print(f"{i:>2}. {w} — {c}")
    print(f"\n[{label}] Sentiment: pos {scores['pos']:.2f} | neu {scores['neu']:.2f} | "
          f"neg {scores['neg']:.2f} | compound {scores['compound']:.2f}")
    print(f"[{label}] Summary: {summary}")

    return {
        "label": label,
        "tokens": tokens,
        "keywords": keywords,
        "scores": scores,
        "summary": summary,
        "bar_img": bar_path,
        "cloud_img": cloud_path,
    }

# ---------- CLI ----------

def main():
    ensure_nltk_data()

    parser = argparse.ArgumentParser(description="Simple NLTK text analyzer")
    parser.add_argument("--file", type=str, help="Path to a text file to analyze")
    parser.add_argument("--text", type=str, help="Raw text to analyze (overrides --file)")

    parser.add_argument("--compare", nargs=2, metavar=("FILE_A","FILE_B"),
                        help="Compare two cleaned text files side-by-side")
    parser.add_argument("--labels", nargs=2, metavar=("LABEL_A","LABEL_B"),
                        help="Optional labels for the two topics (defaults to file basenames)")

    parser.add_argument("--topn", type=int, default=15, help="How many top keywords to show")
    parser.add_argument("--plot", type=str, default="bar",
                        choices=["bar", "cloud", "both", "none"],
                        help="Which visualization to show (single-topic runs only)")
    parser.add_argument("--save", type=str, default=None,
                        help=("Save plot(s) as PNG. If a .png filename and single plot, use exactly that name; "
                              "if multiple plots, '-bar.png'/'-cloud.png' are appended. "
                              "If a directory or stem, files are saved as {kind}_YYYY-MM-DD.png."))
    parser.add_argument("--csv", type=str, default=None,
                        help=("Export results to CSV (single-topic runs only). "
                              "If a .csv filename and single export, use exactly that name; otherwise, "
                              "'-keywords.csv' and '-sentiment.csv' are appended. "
                              "If a directory or stem, files are saved as {kind}_YYYY-MM-DD.csv."))
    parser.add_argument("--json", type=str, default=None,
                        help=("Export a single JSON file with keywords + sentiment + meta (single-topic runs only). "
                              "If a .json filename is provided, use it. "
                              "If a directory or stem is provided, save as results_YYYY-MM-DD.json."))

    parser.add_argument("--pdf", type=str, default=None,
                        help=("Export a polished PDF report. If omitted, saved to out/report_YYYY-MM-DD.pdf. "
                              "Provide a .pdf filename OR a directory; directories will contain report_YYYY-MM-DD.pdf."))
    parser.add_argument("--no-pdf", action="store_true", help="Disable PDF generation.")

    parser.add_argument("--trend", action="store_true",
                        help="Append today's sentiment + top3 keywords to a trend CSV (default: data/trends/sentiment_trend.csv).")
    parser.add_argument("--trend-file", type=str, default=None,
                        help="Custom path for the trend CSV (e.g., data/trends/sentiment_trend.csv).")
    parser.add_argument("--plot-trend", action="store_true",
                        help="After appending, also save a PNG line chart of compound sentiment over time.")
    parser.add_argument("--trend-chart", type=str, default=None,
                        help="Custom path for the trend chart PNG. If a directory, file is trend_sentiment.png inside it.")
    parser.add_argument("--trend-xlsx", type=str, default=None,
                        help="Write an Excel workbook with the trend data and an embedded line chart to this path (e.g., data/trends/sentiment_trend.xlsx).")

    parser.add_argument("--date", type=str, default=None,
                        help="Override the effective date (YYYY-MM-DD) for filenames and trend row (use to backfill).")

    parser.add_argument("--no-show", action="store_true",
                        help="Do not open GUI windows (useful in headless/CI environments).")

    # NER (counts)
    parser.add_argument("--ner", action="store_true",
                        help="Enable spaCy NER and include a Top Entities table in both single-topic and comparative PDFs.")
    parser.add_argument("--ner-csv", type=str, default=None,
                        help="Optional CSV path for entities (single-topic only). Defaults to reports/entities_YYYY-MM-DD.csv "
                             "or alongside --csv as entities_YYYY-MM-DD.csv.")
    parser.add_argument("--ner-csv-dir", type=str, default="reports",
                        help="(compare mode) Directory to save per-side entities CSVs, e.g., reports/ (default).")

    # NEW: Sentiment by Entity
    parser.add_argument("--entity-sentiment", action="store_true",
                        help="Compute sentence-level VADER sentiment per named entity (ORG/PERSON/GPE/etc.). "
                             "Adds a table to PDF and writes CSV.")
    parser.add_argument("--entity-sentiment-min", type=int, default=2,
                        help="Minimum sentence-mentions required to include an entity (default: 2).")
    parser.add_argument("--entity-sentiment-csv", type=str, default=None,
                        help="Path or directory for entity-sentiment CSV. "
                             "Single-topic default: reports/entity_sentiment_YYYY-MM-DD.csv. "
                             "Compare-mode default (dir): reports/ → entity_sentiment_<LABEL>_YYYY-MM-DD.csv")

    # Topics
    parser.add_argument("--topics", type=int, default=0,
                        help="Run TF-IDF + KMeans topic modeling with K clusters (single-topic runs only).")
    parser.add_argument("--topic-terms", type=int, default=10,
                        help="Number of top terms to show per topic.")
    parser.add_argument("--topics-csv", type=str, default=None,
                        help="Where to save topics CSV. If a directory, file is topics_YYYY-MM-DD.csv.")
    parser.add_argument("--topics-dir", type=str, default="charts/topics",
                        help="Directory for per-topic word clouds.")

    # Alerts
    parser.add_argument("--alerts", action="store_true",
                        help="Compare today's trend to yesterday's and include an Alerts section (console + PDF).")

    args = parser.parse_args()

    if args.compare and (args.file or args.text):
        raise SystemExit("Use either --compare FILE_A FILE_B OR a single --file/--text; not both.")

    if args.date:
        try:
            datetime.strptime(args.date, "%Y-%m-%d")
        except ValueError:
            raise SystemExit("Invalid --date format. Use YYYY-MM-DD, e.g., 2025-08-18")
        global _DATE_OVERRIDE
        _DATE_OVERRIDE = args.date

    # -------------- COMPARE MODE --------------
    if args.compare:
        fileA, fileB = map(pathlib.Path, args.compare)
        textA = read_text(fileA, None)
        textB = read_text(fileB, None)
        if args.labels and len(args.labels) == 2:
            labels = (args.labels[0], args.labels[1])
        else:
            labels = (fileA.stem, fileB.stem)

        pdf_path = _resolve_pdf_path(args.pdf)
        out_dir = pdf_path.parent

        A = run_analysis(textA, labels[0], args.topn, out_dir, no_show=True)
        B = run_analysis(textB, labels[1], args.topn, out_dir, no_show=True)

        # Entities (counts)
        if args.ner:
            A["entities"] = extract_entities_spacy(textA)
            B["entities"] = extract_entities_spacy(textB)
            out_dir_csv = pathlib.Path(args.ner_csv_dir) if args.ner_csv_dir else pathlib.Path("reports")
            out_dir_csv.mkdir(parents=True, exist_ok=True)
            ds = _today_str()
            slugA = _slug(labels[0])
            slugB = _slug(labels[1])
            pathA = out_dir_csv / f"entities_{slugA}_{ds}.csv"
            pathB = out_dir_csv / f"entities_{slugB}_{ds}.csv"
            if A["entities"]:
                export_entities_csv(A["entities"], pathA)
            else:
                print(f"ℹ No entities for {labels[0]}; skipping CSV.")
            if B["entities"]:
                export_entities_csv(B["entities"], pathB)
            else:
                print(f"ℹ No entities for {labels[1]}; skipping CSV.")

        # NEW: Entity Sentiment
        if args.entity_sentiment:
            esA = compute_entity_sentiment(textA, min_mentions=args.entity_sentiment_min)
            esB = compute_entity_sentiment(textB, min_mentions=args.entity_sentiment_min)
            A["entity_sent"] = esA
            B["entity_sent"] = esB

            # CSV output (directory suggested)
            if args.entity_sentiment_csv:
                base = pathlib.Path(args.entity_sentiment_csv)
                base.mkdir(parents=True, exist_ok=True) if not base.suffix else base.parent.mkdir(parents=True, exist_ok=True)
            else:
                base = pathlib.Path("reports")
                base.mkdir(parents=True, exist_ok=True)

            ds = _today_str()
            slugA = _slug(labels[0])
            slugB = _slug(labels[1])
            pathA = base / f"entity_sentiment_{slugA}_{ds}.csv" if not base.suffix else base
            pathB = base / f"entity_sentiment_{slugB}_{ds}.csv" if not base.suffix else base.with_name(base.stem + f"_{slugB}.csv")
            if esA:
                export_entity_sentiment_csv(esA, pathA)
            else:
                print(f"ℹ No entity-sentiment rows for {labels[0]}.")
            if esB:
                export_entity_sentiment_csv(esB, pathB)
            else:
                print(f"ℹ No entity-sentiment rows for {labels[1]}.")

        meta = {"date": _today_str(), "labels": labels}
        if not args.no_pdf:
            export_pdf_report_compare(pdf_path, A, B, labels, meta)
        return

    # -------------- SINGLE-TOPIC MODE --------------
    file_path = pathlib.Path(args.file) if args.file else None
    text = read_text(file_path, args.text)

    tokens = preprocess(text)
    keywords = top_keywords(tokens, args.topn)
    scores = sentiment(text)

    print("\nTop Keywords:")
    if keywords:
        for i, (word, count) in enumerate(keywords, start=1):
            print(f"{i:>2}. {word} — {count}")
    else:
        print("(none)")

    print("\nSentiment (VADER):")
    print(f"Positive: {scores['pos']:.2f} | Neutral: {scores['neu']:.2f} | Negative: {scores['neg']:.2f} | Compound: {scores['compound']:.2f}")

    summary_text = narrative_summary(keywords, scores, total_tokens=len(tokens))
    print("\nSummary:")
    print(summary_text)

    multi_plots = args.plot == "both"
    bar_out = _resolve_save_paths(args.save, "bar", multi_plots) if args.plot in ("bar", "both") else None
    cloud_out = _resolve_save_paths(args.save, "cloud", multi_plots) if args.plot in ("cloud", "both") else None

    created_bar = created_cloud = None
    if args.plot in ("bar", "both"):
        created_bar = plot_bar(keywords, bar_out, args.no_show)
    if args.plot in ("cloud", "both"):
        created_cloud = plot_wordcloud(tokens, cloud_out, args.no_show)

    if args.csv:
        multi_exports = True
        kw_csv = _resolve_csv_paths(args.csv, "keywords", multi_exports)
        sn_csv = _resolve_csv_paths(args.csv, "sentiment", multi_exports)
        if kw_csv:
            export_csv_keywords(keywords, kw_csv)
        if sn_csv:
            export_csv_sentiment(scores, sn_csv)

    if args.json:
        json_path = _resolve_json_path(args.json)
        if json_path:
            meta = {"topn": args.topn, "source": str(file_path) if file_path else ("<inline text>" if args.text else "")}
            export_json_combined(keywords, scores, json_path, meta, summary=summary_text)

    entities_rows: List[Tuple[str, str, int]] = []
    if args.ner:
        entities_rows = extract_entities_spacy(text)
        if args.ner_csv:
            ent_csv = pathlib.Path(args.ner_csv)
            if ent_csv.suffix.lower() != ".csv":
                ent_csv.parent.mkdir(parents=True, exist_ok=True)
                ent_csv = ent_csv / f"entities_{_today_str()}.csv"
        elif args.csv:
            ent_csv = _resolve_csv_paths(args.csv, "entities", multi=False)
        else:
            ent_csv = pathlib.Path("reports") / f"entities_{_today_str()}.csv"
        if ent_csv:
            export_entities_csv(entities_rows, ent_csv)
        if entities_rows:
            print("\nTop Entities:")
            for etext, label, cnt in entities_rows[:12]:
                print(f" - {etext} [{label}] — {cnt}")
        else:
            print("\nTop Entities: (none)")

    # NEW: Entity Sentiment (single-topic)
    entity_sent_rows: List[Tuple[str, str, int, float]] = []
    if args.entity_sentiment:
        entity_sent_rows = compute_entity_sentiment(text, min_mentions=args.entity_sentiment_min)
        if entity_sent_rows:
            print("\nEntity Sentiment (avg compound):")
            for et, lab, cnt, avg in entity_sent_rows[:12]:
                print(f" - {et} [{lab}] — mentions {cnt}, avg {avg:.2f}")
        else:
            print("\nEntity Sentiment: (none)")

        # CSV path resolution
        if args.entity_sentiment_csv:
            es_csv = pathlib.Path(args.entity_sentiment_csv)
            if es_csv.suffix.lower() != ".csv":
                es_csv.parent.mkdir(parents=True, exist_ok=True)
                es_csv = es_csv / f"entity_sentiment_{_today_str()}.csv"
        else:
            es_csv = pathlib.Path("reports") / f"entity_sentiment_{_today_str()}.csv"
        export_entity_sentiment_csv(entity_sent_rows, es_csv)

    topics_rows = None
    topic_cloud_paths = None
    if args.topics and args.topics > 0:
        docs = _docs_from_text_lines(text)
        result = run_topics(docs, k=args.topics, top_terms=args.topic_terms)
        if result:
            topics_rows = result["topics"]
            labels = result["labels"]
            tgt = _resolve_csv_paths(args.topics_csv or "reports", "topics", multi=False)
            if tgt:
                export_topics_csv(topics_rows, tgt)
            topic_dir = pathlib.Path(args.topics_dir or "charts/topics")
            topic_cloud_paths = save_topic_wordclouds(docs, labels, k=len(topics_rows), out_dir=topic_dir, no_show=True)

    trend_csv_path = pathlib.Path(args.trend_file) if args.trend_file else pathlib.Path("data/trends/sentiment_trend.csv")
    if args.trend:
        day = _today_str()
        source = str(file_path) if file_path else ("<inline text>" if args.text else "")
        top3 = [w for (w, _) in keywords[:3]]
        append_trend_row(trend_csv_path, day, source, scores, top3)

    trend_chart_path: Optional[pathlib.Path] = None
    if args.plot_trend or args.trend_chart:
        if args.trend_chart:
            c = pathlib.Path(args.trend_chart)
            if c.suffix.lower() == ".png":
                trend_chart_path = c
            else:
                if not c.suffix:
                    if not c.exists() or c.is_dir():
                        c.mkdir(parents=True, exist_ok=True)
                        trend_chart_path = c / "trend_sentiment.png"
                    else:
                        trend_chart_path = c.with_name(f"{c.name}.png")
                else:
                    trend_chart_path = c.with_suffix(".png")
        plot_trend(trend_csv_path, out_path=trend_chart_path, no_show=args.no_show)

    if args.trend_xlsx:
        xlsx_path = pathlib.Path(args.trend_xlsx)
        if not xlsx_path.suffix.lower() == ".xlsx":
            if not xlsx_path.suffix:
                if not xlsx_path.exists() or xlsx_path.is_dir():
                    xlsx_path.mkdir(parents=True, exist_ok=True)
                    xlsx_path = xlsx_path / "sentiment_trend.xlsx"
                else:
                    xlsx_path = xlsx_path.with_name(f"{xlsx_path.name}.xlsx")
            else:
                xlsx_path = xlsx_path.with_suffix(".xlsx")
        export_trend_xlsx(trend_csv_path, xlsx_path)

    # -------- Alerts (compute after trend append so 'today' exists) --------
    alerts: List[str] = []
    if args.alerts:
        alerts = _compute_alerts(trend_csv_path, today=_today_str())
        print("\nAlerts:")
        if alerts:
            for a in alerts:
                print(f" - {a}")
        else:
            print(" (none)")

    # --------- PDF report generation ---------
    if not args.no_pdf:
        pdf_path = _resolve_pdf_path(args.pdf)
        out_dir = pdf_path.parent
        ds = _today_str()
        bar_img = created_bar
        cloud_img = created_cloud

        if bar_img is None:
            bar_img = out_dir / f"bar_{ds}.png"
            plot_bar(keywords, bar_img, no_show=True)
        if cloud_img is None:
            cloud_img = out_dir / f"cloud_{ds}.png"
            plot_wordcloud(tokens, cloud_img, no_show=True)

        trend_rows = load_recent_trend_rows(trend_csv_path, last_n=7) if trend_csv_path.exists() else []
        default_trend_png = pathlib.Path("charts") / "trend_sentiment.png"
        trend_img = None
        candidate = None
        if args.trend_chart:
            candidate = trend_chart_path if trend_chart_path else pathlib.Path(args.trend_chart)
        if trend_rows:
            use_path = candidate if candidate else default_trend_png
            if not use_path.exists():
                trend_img = plot_trend(trend_csv_path, out_path=use_path, no_show=True)
            else:
                trend_img = use_path

        meta = {"topn": args.topn,
                "source": str(file_path) if file_path else ("<inline text>" if args.text else "")}
        if args.topics and topics_rows:
            meta["topics_k"] = len(topics_rows)

        export_pdf_report(
            pdf_path,
            keywords,
            scores,
            summary_text,
            meta,
            bar_img,
            cloud_img,
            trend_rows=trend_rows,
            trend_img=trend_img,
            entities_rows=entities_rows if args.ner else None,
            topics_rows=topics_rows,
            topic_clouds=topic_cloud_paths,
            alerts=alerts if args.alerts else None,
            entity_sent_rows=entity_sent_rows if args.entity_sentiment else None
        )

if __name__ == "__main__":
    main()
