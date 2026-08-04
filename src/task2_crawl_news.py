"""Task 2 - crawl public Shopee support articles into JSON files.

Run from the project root::

    python -m src.task2_crawl_news

Crawl4AI uses installed Google Chrome when available. Otherwise install its
Chromium binary once with::

    python -m playwright install chromium
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "landing" / "news"

# Crawl4AI creates a SQLite cache during import. Keep it outside the repository
# so running this task does not create untracked project files.
os.environ.setdefault("CRAWL4_AI_BASE_DIRECTORY", tempfile.gettempdir())
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Public pages verified on Shopee Vietnam's official help centre. Keeping the
# list in one place makes the dataset reproducible and easy to replace.
ARTICLE_URLS = [
    "https://help.shopee.vn/portal/4/article/79600?seo=1",
    "https://help.shopee.vn/portal/4/article/79198?seo=1",
    "https://help.shopee.vn/portal/4/article/79128?seo=1",
    "https://help.shopee.vn/portal/4/article/79233?seo=1",
    "https://help.shopee.vn/portal/4/article/79467?seo=1",
    "https://help.shopee.vn/portal/4/article/189477?seo=1",
]

MIN_CONTENT_CHARS = 300
MAX_RETRIES = 3


def setup_directory() -> Path:
    """Create and return ``data/landing/news``."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR


def create_browser_config() -> Any:
    """Use system Chrome on Windows, falling back to Playwright Chromium."""
    from crawl4ai import BrowserConfig

    configured_channel = os.getenv("CRAWL_BROWSER_CHANNEL", "").strip()
    chrome_exists = any(
        path.is_file()
        for path in (
            Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),
            Path("C:/Program Files (x86)/Google/Chrome/Application/chrome.exe"),
        )
    )
    channel = configured_channel or ("chrome" if chrome_exists else "chromium")
    return BrowserConfig(
        browser_type="chromium",
        chrome_channel=channel,
        headless=True,
        enable_stealth=True,
        verbose=False,
    )


def _unwrap_result(result: Any) -> Any:
    """Handle both a CrawlResult and CrawlResultContainer."""
    if hasattr(result, "success"):
        return result
    try:
        return result[0]
    except (IndexError, KeyError, TypeError):
        return result


def _markdown_text(markdown: Any) -> str:
    """Normalize Crawl4AI markdown objects across package versions."""
    if markdown is None:
        return ""
    for attribute in ("fit_markdown", "raw_markdown", "markdown_with_citations"):
        value = getattr(markdown, attribute, None)
        if value:
            return str(value).strip()
    return str(markdown).strip()


def _safe_title(metadata: Any, url: str) -> str:
    if isinstance(metadata, dict):
        title = str(metadata.get("title") or "").strip()
        if title:
            return title
    article_id = re.search(r"/article/(\d+)", url)
    return f"Shopee support article {article_id.group(1) if article_id else 'unknown'}"


async def _crawl_with_client(url: str, crawler: Any) -> dict:
    """Crawl one URL with an existing browser client and retry transient errors."""
    from crawl4ai import CacheMode, CrawlerRunConfig

    config = CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS,
        wait_until="domcontentloaded",
        page_timeout=90_000,
        delay_before_return_html=2.0,
        remove_overlay_elements=True,
        remove_consent_popups=True,
        word_count_threshold=10,
        exclude_all_images=True,
        verbose=False,
        log_console=False,
    )

    last_error = "unknown crawl error"
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            crawled = _unwrap_result(await crawler.arun(url=url, config=config))
            if not getattr(crawled, "success", False):
                last_error = str(getattr(crawled, "error_message", "crawl failed"))
                raise RuntimeError(last_error)

            content = _markdown_text(getattr(crawled, "markdown", None))
            if len(content) < MIN_CONTENT_CHARS:
                raise ValueError(
                    f"page returned only {len(content)} characters; it may be blocked or empty"
                )

            metadata = getattr(crawled, "metadata", {}) or {}
            return {
                "url": str(getattr(crawled, "url", "") or url),
                "title": _safe_title(metadata, url),
                "date_crawled": datetime.now(timezone.utc).isoformat(),
                "content_markdown": content,
                "source_domain": urlparse(url).netloc,
                "word_count": len(content.split()),
            }
        except Exception as exc:
            last_error = str(exc)
            if attempt < MAX_RETRIES:
                await asyncio.sleep(2 ** (attempt - 1))

    raise RuntimeError(f"Unable to crawl {url} after {MAX_RETRIES} attempts: {last_error}")


async def crawl_article(url: str, crawler: Any | None = None) -> dict:
    """Crawl one public article and return content plus provenance metadata."""
    if not url.startswith(("https://", "http://")):
        raise ValueError(f"Unsupported URL: {url!r}")

    if crawler is not None:
        return await _crawl_with_client(url, crawler)

    from crawl4ai import AsyncWebCrawler

    browser_config = create_browser_config()
    async with AsyncWebCrawler(config=browser_config) as owned_crawler:
        return await _crawl_with_client(url, owned_crawler)


async def crawl_all(urls: list[str] | None = None) -> list[Path]:
    """Crawl all configured URLs, writing one UTF-8 JSON file per article."""
    from crawl4ai import AsyncWebCrawler

    selected_urls = list(urls or ARTICLE_URLS)
    if len(selected_urls) < 5:
        raise ValueError("Task 2 requires at least five article URLs")

    output_dir = setup_directory()
    saved_files: list[Path] = []
    failures: list[str] = []
    browser_config = create_browser_config()

    async with AsyncWebCrawler(config=browser_config) as crawler:
        for index, url in enumerate(selected_urls, 1):
            print(f"[{index}/{len(selected_urls)}] Crawling: {url}")
            try:
                article = await crawl_article(url, crawler=crawler)
                filepath = output_dir / f"article_{index:02d}.json"
                filepath.write_text(
                    json.dumps(article, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                saved_files.append(filepath)
                print(f"  Saved: {filepath}")
            except Exception as exc:
                failures.append(f"{url}: {exc}")
                print(f"  Failed: {exc}")

    if failures:
        details = "\n".join(f"- {failure}" for failure in failures)
        raise RuntimeError(
            f"Crawled {len(saved_files)}/{len(selected_urls)} articles. Failures:\n{details}"
        )
    return saved_files


if __name__ == "__main__":
    paths = asyncio.run(crawl_all())
    print(f"Done: {len(paths)} articles saved in {DATA_DIR}")
