"""Check that the external links in the learning docs answer. Run by hand, never in CI.

    uv run python scripts/check_links.py                # every page of the book
    uv run python scripts/check_links.py docs/learn/04-dft-fft-and-phasors docs/writing-guide.md

Each link gets one of four results:

    ok           it answered; the page's own title is printed, to compare with the text of the link
    dead         the page or video does not exist (any more), or the video is private
    blocked      the site exists but refuses automated requests: open it in a browser
    unreachable  no usable answer (timeout, DNS, certificate, server error, too many requests):
                 try again later

Two kinds of link are asked elsewhere, because their own page says little:

    YouTube      the page answers 200 even for a removed video, so its public oembed endpoint is
                 asked, which gives the real title and channel
    doi.org      publishers block automated requests, so doi.org is asked for the metadata of the
                 paper, which gives the real title, authors and year

The command exits with 1 if a link is dead or unreachable. It waits between two requests to the
same site and sends nothing about the user or the project.
"""

import argparse
import html
import json
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from http.client import HTTPException
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATHS = [REPO_ROOT / "docs" / "learn"]

USER_AGENT = "Mozilla/5.0 (compatible; link-checker)"
TIMEOUT_S = 20.0
DELAY_S = 1.0  # between two requests to the same site
MAX_BODY = 5_000_000  # bytes; the metadata of a paper can list hundreds of references

LOCAL_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0"}
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}
# These sites leave out a certificate that browsers fetch by themselves and Python does not. We only
# read a public page from them, so it is read without verification, and the result says so.
SHORT_CHAIN_HOSTS = {"ccrma.stanford.edu", "users.soe.ucsc.edu"}
UNKNOWN_ISSUER = 20  # OpenSSL: "unable to get local issuer certificate"
DOI_HOSTS = {"doi.org", "dx.doi.org"}
YOUTUBE_MEDIA = re.compile(r"^/(watch|playlist|embed/|shorts/|live/)")

HTML = "text/html,application/xhtml+xml,*/*;q=0.8"
JSON = "application/json"
DOI_METADATA = "application/vnd.citationstyles.csl+json"

FENCE = re.compile(r"^\s*(```|~~~)")
INLINE_CODE = re.compile(r"(`+).+?\1")
URL = re.compile(r"https?://[^\s<>\"\]]+")
TITLE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)

Status = Literal["ok", "dead", "blocked", "unreachable"]
STATUSES: tuple[Status, ...] = ("dead", "unreachable", "blocked", "ok")  # worst first


@dataclass(frozen=True)
class Response:
    status: int
    url: str  # after redirects
    body: str
    note: str = ""  # anything unusual about the answer


@dataclass(frozen=True)
class Result:
    status: Status
    detail: str


Fetch = Callable[[str, str], Response]  # (url, Accept header)


# --- Reading the pages ---
def extract_links(text: str) -> list[tuple[int, str]]:
    """(line number, URL) of every external link. Code and local servers are skipped."""
    found: list[tuple[int, str]] = []
    in_fence = False
    for number, line in enumerate(text.splitlines(), start=1):
        if FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for match in URL.finditer(INLINE_CODE.sub("", line)):
            url = _trim(match.group())
            if urllib.parse.urlsplit(url).hostname not in LOCAL_HOSTS:
                found.append((number, url))
    return found


def _trim(url: str) -> str:
    """Cut the Markdown and punctuation after a URL, keeping balanced parentheses inside it."""
    depth = 0
    for i, char in enumerate(url):
        depth += {"(": 1, ")": -1}.get(char, 0)
        if depth < 0:  # the `)` that closes `[text](url)` or a parenthesis of the sentence
            url = url[:i]
            break
    return url.rstrip(".,;:!?*'")


# --- Asking the sites ---
def fetch(url: str, accept: str) -> Response:
    """GET a URL. An HTTP error is a response too; a network error raises `OSError`."""
    safe_url = urllib.parse.quote(url, safe=":/?#[]@!$&'()*+,;=%~")
    headers = {"User-Agent": USER_AGENT, "Accept": accept}
    request = urllib.request.Request(safe_url, headers=headers)
    try:
        return _read(request)
    except urllib.error.URLError as error:
        unknown_issuer = getattr(error.reason, "verify_code", None) == UNKNOWN_ISSUER
        if not unknown_issuer or _host(url) not in SHORT_CHAIN_HOSTS:
            raise
        unverified = ssl.create_default_context()
        unverified.check_hostname = False
        unverified.verify_mode = ssl.CERT_NONE
        reply = _read(request, unverified)
        if _host(reply.url) not in SHORT_CHAIN_HOSTS:  # it redirected to another site
            raise
        notes = [reply.note, "certificate not verified"]
        return replace(reply, note=", ".join(filter(None, notes)))


def _host(url: str) -> str | None:
    return urllib.parse.urlsplit(url).hostname


def _read(request: urllib.request.Request, context: ssl.SSLContext | None = None) -> Response:
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S, context=context) as reply:
            kind = reply.headers.get_content_type()
            if "html" not in kind and "json" not in kind:
                return Response(reply.status, reply.url, "", note=kind)
            body = reply.read(MAX_BODY).decode("utf-8", "replace")
            return Response(reply.status, reply.url, body)
    except urllib.error.HTTPError as error:
        with error:
            return Response(error.code, error.url or request.full_url, "")


def check(url: str, fetch: Fetch = fetch) -> Result:
    parts = urllib.parse.urlsplit(url)
    try:
        if parts.hostname == "youtu.be" or (
            parts.hostname in YOUTUBE_HOSTS and YOUTUBE_MEDIA.match(parts.path)
        ):
            query = urllib.parse.urlencode({"format": "json", "url": url})
            return _youtube_result(fetch(f"https://www.youtube.com/oembed?{query}", JSON))
        if parts.hostname in DOI_HOSTS:
            return _doi_result(fetch(url, DOI_METADATA))
        return _page_result(url, fetch(url, HTML))
    except (OSError, HTTPException) as error:  # URLError and TimeoutError are OSErrors
        return Result("unreachable", str(error) or type(error).__name__)
    except (ValueError, KeyError) as error:
        return Result("unreachable", f"unexpected answer: {error!r}")


def _youtube_result(reply: Response) -> Result:
    if reply.status == 200:
        video = json.loads(reply.body)
        return Result("ok", f"{video['title']} | {video['author_name']}")
    if reply.status in (400, 403, 404):
        return Result("dead", f"no such video, or it is private (HTTP {reply.status})")
    if reply.status == 401:
        return Result("blocked", "embedding is disabled, so its title is unknown (HTTP 401)")
    return _error_result(reply)


def _doi_result(reply: Response) -> Result:
    if reply.status != 200:
        return _error_result(reply)
    paper = json.loads(reply.body)
    authors = ", ".join(a.get("family") or a.get("literal", "?") for a in paper.get("author", []))
    year = str(paper.get("issued", {}).get("date-parts", [[""]])[0][0] or "")
    return Result("ok", " | ".join(part for part in (paper["title"], authors, year) if part))


def _page_result(url: str, reply: Response) -> Result:
    if reply.status == 202 or reply.status >= 400:  # 202 is an empty page that some sites give bots
        return _error_result(reply, asked=url)
    asked, final = urllib.parse.urlsplit(url), urllib.parse.urlsplit(reply.url)
    if asked.path.strip("/") and not final.path.strip("/") and not final.query:
        return Result("dead", f"redirects to the home page {reply.url}")
    match = TITLE.search(reply.body)
    title = " ".join(html.unescape(match.group(1)).split()) if match else "(no title)"
    note = f" ({reply.note})" if reply.note else ""
    return Result("ok", title + note + _moved(url, reply.url))


def _error_result(reply: Response, asked: str | None = None) -> Result:
    detail = f"HTTP {reply.status}" + (_moved(asked, reply.url) if asked else "")
    if reply.status in (404, 410):
        return Result("dead", detail)
    if reply.status == 429 or reply.status >= 500:
        return Result("unreachable", detail)
    return Result("blocked", detail)


def _moved(asked: str, final: str) -> str:
    return "" if final == asked else f" -> {final}"


# --- The command ---
def _short(page: Path) -> Path:
    page = page.resolve()
    return page.relative_to(REPO_ROOT) if page.is_relative_to(REPO_ROOT) else page


def check_all(urls: Sequence[str], fetch: Fetch, delay: float) -> dict[str, Result]:
    """Sites in parallel, and one site's links one after another with a pause in between."""
    by_site: dict[str, list[str]] = defaultdict(list)
    for url in urls:
        by_site[urllib.parse.urlsplit(url).hostname or ""].append(url)

    def check_site(site_urls: list[str]) -> list[tuple[str, Result]]:
        results: list[tuple[str, Result]] = []
        for i, url in enumerate(site_urls):
            if i > 0:
                time.sleep(delay)
            results.append((url, check(url, fetch)))
        return results

    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(pair for site in pool.map(check_site, by_site.values()) for pair in site)


def main(argv: Sequence[str] | None = None, *, fetch: Fetch = fetch, delay: float = DELAY_S) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("paths", nargs="*", help="Markdown files or folders (default: docs/learn)")
    args = parser.parse_args(argv)

    places: dict[str, list[str]] = defaultdict(list)
    for root in map(Path, args.paths or DEFAULT_PATHS):
        if not root.exists():
            parser.error(f"no such file or folder: {root}")
        for page in sorted(root.rglob("*.md")) if root.is_dir() else [root]:
            for line, url in extract_links(page.read_text(encoding="utf-8")):
                places[url].append(f"{_short(page)}:{line}")

    results = check_all(list(places), fetch, delay)
    for status in STATUSES:
        for url, result in results.items():
            if result.status == status:
                print(f"{status:<12} {url}\n{'':<12} {result.detail}")
                print(f"{'':<12} in {', '.join(places[url])}")
    counts = {s: sum(r.status == s for r in results.values()) for s in STATUSES}
    print(f"\n{len(results)} links: " + ", ".join(f"{n} {s}" for s, n in counts.items()))
    return 1 if counts["dead"] or counts["unreachable"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
