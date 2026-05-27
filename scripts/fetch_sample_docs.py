"""
Download Wikipedia articles as plain-text files for testing Knowa's graph extraction.

Usage:
    python scripts/fetch_sample_docs.py --out /tmp/sample_docs
    knowa index /tmp/sample_docs --name "Knowa Sample Docs"
"""
import argparse
import time
from pathlib import Path

import requests

ARTICLES = [
    # AI companies & people
    "OpenAI", "Anthropic", "DeepMind", "Sam Altman", "Demis Hassabis",
    "Geoffrey Hinton", "Yann LeCun", "Elon Musk", "Ilya Sutskever",
    # Tech companies
    "Google", "Microsoft", "Apple Inc.", "Amazon (company)",
    "Meta Platforms", "Nvidia", "Tesla, Inc.",
    # AI products / research
    "GPT-4", "AlphaGo", "ImageNet", "Large language model",
]

API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "KnowaTest/1.0 (sample dataset downloader)"}


def fetch_article(title: str) -> str | None:
    params = {
        "action": "query",
        "titles": title,
        "prop": "extracts",
        "explaintext": 1,
        "exsectionformat": "plain",
        "format": "json",
        "redirects": 1,
    }
    try:
        r = requests.get(API, params=params, headers=HEADERS, timeout=15)
        r.raise_for_status()
        pages = r.json()["query"]["pages"]
        page = next(iter(pages.values()))
        if "missing" in page:
            return None
        return page.get("extract", "")
    except Exception as exc:
        print(f"  ✗  {title}: {exc}")
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/tmp/knowa_sample_docs",
                        help="Output directory (created if missing)")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving to: {out_dir}\n")

    ok = 0
    for title in ARTICLES:
        text = fetch_article(title)
        if text and len(text) > 500:
            safe = title.replace("/", "-").replace(" ", "_")
            safe = "".join(c for c in safe if c.isalnum() or c in "-_") + ".txt"
            path = out_dir / safe
            path.write_text(text, encoding="utf-8")
            print(f"  ✓  {title}  ({len(text):,} chars)")
            ok += 1
        elif text is not None:
            print(f"  ✗  {title}: article too short or missing")
        time.sleep(0.2)

    print(f"\nDone: {ok}/{len(ARTICLES)} articles → {out_dir}")
    print(f"\nNext:")
    print(f'  knowa index "{out_dir}" --name "Knowa Sample Docs"')
    print(f"  Or use the Admin UI → Add Local Directory → Full Index")


if __name__ == "__main__":
    main()
