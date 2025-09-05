#!/usr/bin/env python3
"""
Scrape Freshservice API docs (starting at the ticket attributes section) with polite crawling,
anchor-aware section extraction, and resilient retries.

Usage:
    python scraper.py --start https://api.freshservice.com/#ticket_attributes \
                      --allow api.freshservice.com --also-allow support.freshservice.com \
                      --out docs_raw --max-pages 60
"""
from __future__ import annotations
import argparse, time, re, json, os, sys, urllib.parse
from dataclasses import dataclass
from typing import Iterable, Set, Dict, List, Tuple, Optional
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

HEADERS = {
    "User-Agent": "FreshserviceRAGBot/1.0 (+https://example.com; contact: local)",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "keep-alive",
}

@dataclass
class Page:
    url: str
    status: int
    html: str

def fetch(url: str, timeout: int = 20, retries: int = 3, backoff: float = 1.5) -> Optional[Page]:
    last_exc = None
    for i in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            if r.status_code == 200 and r.text.strip():
                return Page(url=url, status=r.status_code, html=r.text)
            elif r.status_code in (403, 429, 503):
                time.sleep(backoff * (i+1))
            else:
                return Page(url=url, status=r.status_code, html=r.text)
        except Exception as e:
            last_exc = e
            time.sleep(backoff * (i+1))
    sys.stderr.write(f"[warn] fetch failed: {url} ({last_exc})\n")
    return None

def is_allowed(url: str, allow_hosts: Set[str]) -> bool:
    try:
        host = urllib.parse.urlparse(url).netloc
    except Exception:
        return False
    return host in allow_hosts

def normalize_url(href: str, base: str) -> Optional[str]:
    if not href:
        return None
    u = urllib.parse.urljoin(base, href)
    # strip fragments for queueing; we capture anchors as in-page sections separately
    return u

def save_doc(base_dir: str, url: str, html: str) -> str:
    safe = re.sub(r'[^a-zA-Z0-9._-]+', '_', url.strip('/'))
    path = os.path.join(base_dir, f"{safe}.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path

def extract_links(html: str, base_url: str, allow_hosts: Set[str]) -> List[str]:
    soup = BeautifulSoup(html, "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        href = normalize_url(a.get("href"), base_url)
        if not href: continue
        if not is_allowed(href, allow_hosts): continue
        # Avoid non-http(s)
        if not href.startswith(("http://","https://")): continue
        # Avoid mailto, javascript
        if href.startswith("javascript:") or href.startswith("mailto:"): continue
        links.append(href)
    # Dedup & keep order
    seen = set(); out=[]
    for l in links:
        if l not in seen:
            seen.add(l); out.append(l)
    return out

def anchor_sections(html: str, anchor_id: str) -> str:
    """
    If the page contains the anchor, we attempt to extract that section and a window around it.
    Otherwise, return full page.
    """
    soup = BeautifulSoup(html, "html.parser")
    target = soup.select_one(f"*[id='{anchor_id}'], a[name='{anchor_id}']")
    if not target:
        return html  # fallback
    # Collect heading section: up to next heading of same level
    # Find nearest heading ancestor or sibling
    heading = target
    while heading and heading.name not in ("h1","h2","h3","h4","h5","h6"):
        heading = heading.find_parent(["h1","h2","h3","h4","h5","h6"])
        if heading: break
        heading = target.find_previous(["h1","h2","h3","h4","h5","h6"])
        break
    if not heading:
        return str(target)
    level = int(heading.name[1])
    section = [str(heading)]
    for sib in heading.find_all_next():
        if sib.name in ("h1","h2","h3","h4","h5","h6"):
            if int(sib.name[1]) <= level:
                break
        section.append(str(sib))
    return "\n".join(section)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="Start URL (e.g., https://api.freshservice.com/#ticket_attributes)")
    ap.add_argument("--allow", action="append", required=True, help="Allowed host (can repeat)")
    ap.add_argument("--also-allow", action="append", default=[], help="Additional allowed host(s)")
    ap.add_argument("--out", default="docs_raw", help="Output folder")
    ap.add_argument("--max-pages", type=int, default=60)
    args = ap.parse_args()

    allow_hosts = set(args.allow + args.also_allow)
    os.makedirs(args.out, exist_ok=True)

    q: List[str] = [args.start]
    seen: Set[str] = set()
    pages = 0

    pbar = tqdm(total=args.max_pages, desc="Scraping", unit="page")
    while q and pages < args.max_pages:
        url = q.pop(0)
        if url in seen: 
            continue
        seen.add(url)
        if not is_allowed(url, allow_hosts):
            continue

        page = fetch(url)
        if not page:
            continue

        # If start has an anchor, prioritize that section
        parsed = urllib.parse.urlparse(url)
        anchor = parsed.fragment
        html_to_save = page.html
        if anchor:
            try:
                html_to_save = anchor_sections(page.html, anchor)
            except Exception:
                pass

        save_doc(args.out, url, html_to_save)
        pages += 1
        pbar.update(1)

        # Enqueue more links from this page (same hosts only)
        for link in extract_links(page.html, url, allow_hosts):
            if link not in seen and link not in q:
                q.append(link)

        time.sleep(0.8)  # be polite

    pbar.close()
    meta = {"start": args.start, "allow_hosts": list(allow_hosts), "fetched": pages}
    with open(os.path.join(args.out, "_crawl_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Done. Saved ~{pages} pages into {args.out}")

if __name__ == "__main__":
    main()
