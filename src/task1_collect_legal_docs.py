"""Task 1 - collect public e-commerce policy documents as PDF snapshots.

Shopee publishes these policies as web pages rather than direct PDF files. This
module crawls the official pages, records provenance, and creates readable PDF
snapshots in ``data/landing/legal``.

Run from the project root::

    python -m src.task1_collect_legal_docs
"""

from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "landing" / "legal"

# customer_role is required by the K4 variant and later becomes chunk metadata.
LEGAL_SOURCES = [
    {
        "title": "Chính sách trả hàng và hoàn tiền Shopee",
        "url": "https://help.shopee.vn/portal/4/article/77251?seo=1",
        "filename": "returns-refund-policy-shopee.pdf",
        "customer_role": "both",
        "document_type": "policy",
    },
    {
        "title": "Điều khoản dịch vụ Shopee",
        "url": "https://help.shopee.vn/portal/4/article/77243?seo=1",
        "filename": "terms-of-service-shopee.pdf",
        "customer_role": "both",
        "document_type": "terms",
    },
    {
        "title": "Điều khoản dịch vụ Shopee Mall",
        "url": "https://help.shopee.vn/portal/4/article/77262?seo=1",
        "filename": "shopee-mall-terms.pdf",
        "customer_role": "both",
        "document_type": "terms",
    },
]


def setup_directory() -> Path:
    """Create and return ``data/landing/legal``."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR


def _find_unicode_font() -> Path:
    """Find a TrueType font containing Vietnamese glyphs on Windows/Linux."""
    candidates = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/calibri.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
    ]
    for font in candidates:
        if font.is_file():
            return font
    raise FileNotFoundError(
        "No Vietnamese-compatible TTF font found. Install Arial, Calibri, or DejaVu Sans."
    )


def _plain_text(markdown: str) -> str:
    """Remove noisy Markdown syntax while preserving policy text."""
    text = re.sub(r"!\[[^]]*]\([^)]*\)", "", markdown)
    text = re.sub(r"\[([^]]+)]\(([^)]+)\)", r"\1 (\2)", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"[*_`~]", "", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _write_pdf(document: dict[str, Any], content: str, output_path: Path) -> None:
    """Create a Unicode PDF snapshot with source and role metadata."""
    from fpdf import FPDF

    font_path = _find_unicode_font()
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(16, 16, 16)
    pdf.add_font("Unicode", fname=str(font_path))
    pdf.add_page()

    pdf.set_font("Unicode", size=16)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(0, 8, document["title"])
    pdf.ln(2)

    pdf.set_font("Unicode", size=9)
    metadata_lines = [
        f"Nguồn: {document['url']}",
        f"Ngày thu thập (UTC): {document['date_collected']}",
        f"Đối tượng: {document['customer_role']}",
        f"Loại tài liệu: {document['document_type']}",
    ]
    for line in metadata_lines:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 5, line)
    pdf.ln(3)

    pdf.set_font("Unicode", size=10)
    # Paragraph-by-paragraph output avoids oversized cells and preserves breaks.
    for paragraph in _plain_text(content).split("\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            pdf.ln(3)
            continue
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 5.5, paragraph)

    pdf.output(str(output_path))


async def collect_documents(sources: list[dict[str, str]] | None = None) -> list[Path]:
    """Crawl at least three official policies and save PDF snapshots + manifest."""
    try:
        from .task2_crawl_news import crawl_article, create_browser_config
    except ImportError:  # Supports ``python src/task1_collect_legal_docs.py`` too.
        from task2_crawl_news import crawl_article, create_browser_config

    selected_sources = list(sources or LEGAL_SOURCES)
    if len(selected_sources) < 3:
        raise ValueError("Task 1 requires at least three policy documents")

    output_dir = setup_directory()
    collected: list[dict[str, Any]] = []
    saved_files: list[Path] = []
    failures: list[str] = []

    # Reuse one browser process for all three pages.
    from crawl4ai import AsyncWebCrawler

    browser_config = create_browser_config()
    async with AsyncWebCrawler(config=browser_config) as crawler:
        for index, source in enumerate(selected_sources, 1):
            print(f"[{index}/{len(selected_sources)}] Collecting: {source['url']}")
            try:
                article = await crawl_article(source["url"], crawler=crawler)
                document = {
                    **source,
                    "title": article.get("title") or source["title"],
                    "date_collected": datetime.now(timezone.utc).isoformat(),
                    "word_count": article["word_count"],
                }
                output_path = output_dir / source["filename"]
                _write_pdf(document, article["content_markdown"], output_path)
                if output_path.stat().st_size <= 1024:
                    raise ValueError(f"generated PDF is unexpectedly small: {output_path.stat().st_size} bytes")

                document["local_file"] = output_path.name
                collected.append(document)
                saved_files.append(output_path)
                print(f"  Saved: {output_path}")
            except Exception as exc:
                failures.append(f"{source['url']}: {exc}")
                print(f"  Failed: {exc}")

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(collected, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if failures:
        details = "\n".join(f"- {failure}" for failure in failures)
        raise RuntimeError(
            f"Collected {len(saved_files)}/{len(selected_sources)} documents. Failures:\n{details}"
        )
    return saved_files


if __name__ == "__main__":
    paths = asyncio.run(collect_documents())
    print(f"Done: {len(paths)} policy documents saved in {DATA_DIR}")
