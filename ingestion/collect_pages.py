"""Collect page text from an existing JSONL URL list. Run only when refreshing data."""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import clean_space, write_json


def scrape_page(url, session):
    from bs4 import BeautifulSoup

    response = session.get(url, timeout=15)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    for tag in soup.find_all(["nav", "footer", "header", "script", "style", "aside", "noscript", "iframe"]):
        tag.decompose()

    title_element = soup.find("h1")
    if title_element is None:
        title_element = soup.find("title")

    title = url
    if title_element is not None:
        candidate_title = title_element.get_text(strip=True)
        if candidate_title:
            title = candidate_title

    main = soup.find("main")
    if main is None:
        main = soup.find("div", {"id": "main"})
    if main is None:
        main = soup.find("div", {"class": "main-content"})
    if main is None:
        main = soup.body
    if main is None:
        return None

    text = clean_space(main.get_text(separator=" ", strip=True))
    if len(text) < 100:
        return None

    return {"url": url, "title": title, "text": title + " - " + text}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--delay", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError("Choose a new output file")
    if args.delay < 0.3 or args.limit < 0:
        parser.error("Delay must be at least 0.3 seconds; limit cannot be negative")

    import requests

    urls = []
    seen = set()
    with args.urls.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            url = json.loads(line)["url"]
            if url not in seen:
                urls.append(url)
                seen.add(url)

    if args.limit > 0:
        urls = urls[:args.limit]

    documents = []
    failures = []
    with requests.Session() as session:
        session.headers["User-Agent"] = "CampusRAG/1.0"
        for position, url in enumerate(urls, start=1):
            try:
                document = scrape_page(url, session)
                if document is not None:
                    documents.append(document)
            except requests.RequestException as error:
                failures.append({"url": url, "error": str(error)})

            if position % 100 == 0:
                write_json(args.output, documents)
                print("Visited", position, "of", len(urls), "pages", flush=True)
            time.sleep(args.delay)

    write_json(args.output, documents)
    write_json(args.output.with_suffix(".errors.json"), failures)
    print("Saved", len(documents), "documents")


if __name__ == "__main__":
    main()
