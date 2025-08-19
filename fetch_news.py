# fetch_news.py — fetch headlines/snippets from Google News RSS or any RSS feed
# HTML stripping, entity decoding, URL removal, whitespace normalization,
# and flexible output naming: --out, --out-stem, or --name-from-query.
#
# Usage examples:
#   python fetch_news.py --query "Acme Coffee" --limit 300 --out data/Acme_Coffee.txt
#   python fetch_news.py --query "Air Canada" --limit 200 --out-stem data/Air_Canada
#   python fetch_news.py --query "WestJet" --limit 200 --name-from-query --dir data
#   python fetch_news.py --feed https://rss.cnn.com/rss/edition.rss --limit 200 --out-stem data/cnn_world
#
# Default outputs (if none of the above are provided):
#   data/raw/news_YYYY-MM-DD.jsonl
#   data/aggregate/news_YYYY-MM-DD.txt
#
# Notes:
# - We inject Windows trust store (truststore.inject_into_ssl) to avoid TLS issues on corporate networks.
# - Google News RSS URL pattern we assemble for --query:
#   https://news.google.com/rss/search?q=<urlencoded>&hl=en-US&gl=US&ceid=US:en

import argparse, datetime, json, pathlib, sys, time, urllib.parse, re, html

# 1) Use Windows trust store if available (fixes corporate SSL inspection issues)
try:
    import truststore  # pip install truststore
    truststore.inject_into_ssl()
except Exception:
    pass

import feedparser   # pip install feedparser
from bs4 import BeautifulSoup  # pip install beautifulsoup4 (optionally lxml)

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
_WS_RE = re.compile(r"\s+")

def clean_html_to_text(raw: str) -> str:
    """Strip HTML, decode entities, remove URLs, normalize whitespace."""
    if not raw:
        return ""
    text = html.unescape(raw)
    soup = BeautifulSoup(text, "lxml")
    text = soup.get_text(separator=" ")
    text = _URL_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text

def build_google_news_url(query: str) -> str:
    q = urllib.parse.quote_plus(query)
    return f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"

def parse_feed(url: str) -> feedparser.FeedParserDict:
    return feedparser.parse(url)

def _slug(s: str) -> str:
    """Turn free text into a filesystem-friendly slug (keep Unicode word chars)."""
    s = s.strip()
    # Replace non-word (excluding '-') with underscores; collapse repeats
    s = re.sub(r"[^\w\-]+", "_", s, flags=re.UNICODE)
    s = re.sub(r"_+", "_", s, flags=re.UNICODE).strip("_")
    return s or "unnamed"

def _infer_paths(dir_arg: str | None,
                 out_arg: str | None,
                 out_stem_arg: str | None,
                 name_from_query: bool,
                 query: str | None,
                 feed_list: list[str] | None) -> tuple[pathlib.Path, pathlib.Path]:
    """
    Decide where to save:
      Priority:
        1) --out: aggregate goes to that exact .txt, raw JSONL uses same stem + .jsonl
        2) --out-stem: writes <stem>.txt and <stem>.jsonl
        3) --name-from-query (requires --query): uses slug(query) under --dir (default 'data')
        4) Default: date-stamped in data/raw + data/aggregate
    Returns (raw_jsonl_path, aggregate_txt_path).
    """
    # --out takes absolute precedence
    if out_arg:
        out_path = pathlib.Path(out_arg)
        if out_path.suffix.lower() != ".txt":
            if out_path.suffix == "":
                out_path = out_path.with_suffix(".txt")
            else:
                out_path = out_path.with_suffix(".txt")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        return out_path.with_suffix(".jsonl"), out_path

    # --out-stem next
    if out_stem_arg:
        stem_path = pathlib.Path(out_stem_arg)
        stem_path.parent.mkdir(parents=True, exist_ok=True)
        return stem_path.with_suffix(".jsonl"), stem_path.with_suffix(".txt")

    # --name-from-query (only meaningful with --query)
    if name_from_query and query:
        base = pathlib.Path(dir_arg or "data")
        base.mkdir(parents=True, exist_ok=True)
        slug = _slug(query)
        out_txt = base / f"{slug}.txt"
        out_jsonl = base / f"{slug}.jsonl"
        return out_jsonl, out_txt

    # Fallback: date-stamped layout under --dir
    base = pathlib.Path(dir_arg or "data")
    raw_dir = base / "raw"
    agg_dir = base / "aggregate"
    raw_dir.mkdir(parents=True, exist_ok=True)
    agg_dir.mkdir(parents=True, exist_ok=True)
    today = datetime.datetime.now().strftime("%Y-%m-%d")
    raw_jsonl = raw_dir / f"news_{today}.jsonl"
    aggregate_txt = agg_dir / f"news_{today}.txt"
    return raw_jsonl, aggregate_txt

def main():
    ap = argparse.ArgumentParser(description="Fetch news from Google News RSS and/or custom RSS feeds (HTML-cleaned)")
    source_group = ap.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--query", help="Google News search query (e.g., 'Acme Coffee')")
    source_group.add_argument("--feed", action="append", help="One or more RSS feed URLs (can repeat --feed)")

    ap.add_argument("--limit", type=int, default=300, help="Max total items to collect")
    ap.add_argument("--since-days", type=int, default=7, help="Only include items published within this many days (if timestamps available)")

    ap.add_argument("--dir", default="data", help="Base data directory (used when no explicit output path is supplied)")

    # Output naming options (mutually exclusive for clarity)
    out_group = ap.add_mutually_exclusive_group()
    out_group.add_argument("--out", default=None,
                           help="Explicit output .txt file for cleaned aggregate text (e.g., data/Air_Canada.txt). A matching .jsonl is saved alongside.")
    out_group.add_argument("--out-stem", default=None,
                           help="Convenience: path stem for outputs (writes <stem>.txt and <stem>.jsonl). E.g., data/Air_Canada")
    out_group.add_argument("--name-from-query", action="store_true",
                           help="Auto-name outputs using a slug of --query under --dir (writes <dir>/<slug>.txt and .jsonl).")

    args = ap.parse_args()

    if args.name_from_query and not args.query:
        print("⚠ --name-from-query was given but no --query provided; falling back to date-stamped filenames.", file=sys.stderr)

    raw_jsonl, aggregate_txt = _infer_paths(args.dir, args.out, args.out_stem, args.name_from_query, args.query, args.feed)

    urls = []
    if args.query:
        urls.append(build_google_news_url(args.query))
    if args.feed:
        urls.extend(args.feed)

    cutoff = time.time() - args.since_days * 24 * 3600

    count = 0
    with raw_jsonl.open("w", encoding="utf-8") as raw_out, aggregate_txt.open("w", encoding="utf-8") as agg_out:
        for url in urls:
            feed = parse_feed(url)
            if getattr(feed, "bozo", False):
                print(f"⚠ Warning: problem parsing feed: {url} ({getattr(feed, 'bozo_exception', '')})", file=sys.stderr)

            entries = getattr(feed, "entries", [])
            for e in entries:
                title_raw = (getattr(e, "title", "") or "").strip()
                summary_raw = (getattr(e, "summary", "") or getattr(e, "description", "") or "").strip()
                link = (getattr(e, "link", "") or "").strip()

                # Time handling
                published = None
                ts = None
                for attr in ("published_parsed", "updated_parsed"):
                    t = getattr(e, attr, None)
                    if t:
                        ts = time.mktime(t)
                        published = time.strftime("%Y-%m-%dT%H:%M:%SZ", t)
                        break

                # Filter by --since-days if we have a timestamp
                if ts is not None and ts < cutoff:
                    continue

                # CLEAN the textual fields
                title = clean_html_to_text(title_raw)
                summary = clean_html_to_text(summary_raw)

                # Write RAW+cleaned to JSONL for auditing
                obj = {
                    "title_raw": title_raw,
                    "summary_raw": summary_raw,
                    "title": title,
                    "summary": summary,
                    "link": link,
                    "published": published,
                    "source_feed": url,
                }
                raw_out.write(json.dumps(obj, ensure_ascii=False) + "\n")

                # Aggregate text = cleaned title + cleaned summary
                text = f"{title} {summary}".strip()
                if text:
                    agg_out.write(text.replace("\n", " ") + "\n")

                count += 1
                if count >= args.limit:
                    break

            if count >= args.limit:
                break

    print(f"Saved raw:        {raw_jsonl}")
    print(f"Saved aggregate:  {aggregate_txt}")
    print(f"Total items:      {count}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("ERROR:", e, file=sys.stderr)
        sys.exit(1)
