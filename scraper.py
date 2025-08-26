#!/usr/bin/env python3
# scraper.py — extract CBC JSP section titles, fragment‑URLs, and bodies

import time
import json
from urllib.parse import urljoin

from requests_html import HTMLSession
from bs4 import BeautifulSoup
import pyppeteer
import re
import json

# Configs
ROOT_URL       = "https://cbc.radio-canada.ca/en/vision/governance/journalistic-standards-and-practices/"
OUTPUT_FILE    = "guidelines.jsonl"
RENDER_SLEEP   = 2 # seconds to wait after JS render
RENDER_TIMEOUT = 380 # seconds for render()
REQUEST_DELAY  = 0.5 # seconds between requests

# Helpers
def safe_render(resp, **kw):
    """
    Render JS on the page but ignore the “Target.closeTarget” NetworkError
    that happens if pyppeteer tries to close a tab twice.
    """
    try:
        resp.html.render(keep_page=True, **kw)
    except pyppeteer.errors.NetworkError as e:
        if "Target.closeTarget" not in str(e):
            raise


def fetch_sections(url: str):
    """
    Fetches a sub-page and returns a list of {subtitle, body} dicts.
    """
    session = HTMLSession()
    resp = session.get(url, timeout=20)
    safe_render(resp, timeout=RENDER_TIMEOUT, sleep=RENDER_SLEEP)

    soup = BeautifulSoup(resp.html.html, "html.parser")
    panels = soup.select('.panel') or soup.select('.accordion-panel')
    sections = []

    for panel in panels:
        title_el = panel.select_one('.panel-title') or panel.select_one('.accordion-header')
        body_el  = panel.select_one('.panel-body')  or panel.select_one('.accordion-content')
        subtitle = title_el.get_text(strip=True) if title_el else ''
        body     = body_el.get_text(strip=True)  if body_el  else ''
        sections.append({"subtitle": subtitle, "body": body})

    return sections


def slugify(title: str) -> str:
    slug = title.lower()
    slug = re.sub(r"[’'‘“”:()&,]", "", slug)
    slug = re.sub(r"[^a-z0-9]+", "-", slug)
    return slug.strip('-')


def get_main_sections(soup):
    """
    Extracts the inline sections (titles and fragment URLs) from the landing page.
    Returns a list of dicts with title, url, and nested sections.
    """
    titles = [h.get_text(strip=True) for h in soup.select('.policy-title')]
    records = []
    f = open(OUTPUT_FILE, "a", encoding="utf-8")

    for title in titles[18:]:
        print("fetching", title)
        slug = slugify(title)
        url  = urljoin(ROOT_URL, slug)
        # fetch subsections
        subsections = fetch_sections(url)
       
        record = {
            "title": title,
            "url":   url,
            "sections": subsections
        }
        # write one JSON object per line
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        time.sleep(REQUEST_DELAY)

    f.close()




def convert_jsonl_to_json(jsonl_path, json_path):
    # Read each line of the JSONL file
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        json_list = [json.loads(line) for line in f if line.strip()]  # skip empty lines

    # Write as a JSON array to the new file
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_list, f, indent=2, ensure_ascii=False)

    print(f"Converted '{jsonl_path}' to '{json_path}'.")


def main():
    session = HTMLSession()
    print(f"→ Fetching & rendering landing page: {ROOT_URL}")
    resp = session.get(ROOT_URL, timeout=20)
    safe_render(resp, timeout=RENDER_TIMEOUT, sleep=RENDER_SLEEP)

    soup = BeautifulSoup(resp.html.html, "html.parser")
    get_main_sections(soup)
    convert_jsonl_to_json("guidelines.jsonl", "guidelines.json")

if __name__ == '__main__':
    main()
