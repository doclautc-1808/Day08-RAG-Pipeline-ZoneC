"""Task 3 - standardize landing documents as UTF-8 Markdown.

Run from the project root::

    python -m src.task3_convert_markdown

Legal PDF/DOCX files are converted with Microsoft MarkItDown. Crawled JSON
articles already contain Markdown, so this module validates that payload and
adds consistent YAML metadata. Directory structure is preserved under
``data/standardized``.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from markitdown import MarkItDown

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LANDING_DIR = PROJECT_ROOT / "data" / "landing"
OUTPUT_DIR = PROJECT_ROOT / "data" / "standardized"
LEGAL_EXTENSIONS = {".pdf", ".docx", ".doc"}
NEWS_EXTENSIONS = {".json", ".html", ".htm", ".md", ".txt"}
MIN_OUTPUT_CHARS = 200


def _yaml_value(value: Any) -> str:
    """Encode scalar metadata as JSON, which is also valid YAML."""
    return json.dumps(value, ensure_ascii=False)


def _front_matter(metadata: dict[str, Any]) -> str:
    lines = ["---"]
    for key, value in metadata.items():
        if value is not None and value != "":
            lines.append(f"{key}: {_yaml_value(value)}")
    lines.extend(["---", ""])
    return "\n".join(lines)


def _sha256(filepath: Path) -> str:
    digest = hashlib.sha256()
    with filepath.open("rb") as file_handle:
        for block in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_markdown(output_path: Path, metadata: dict[str, Any], content: str) -> Path:
    normalized = content.replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(normalized) < MIN_OUTPUT_CHARS:
        raise ValueError(
            f"converted content is too short ({len(normalized)} characters): {output_path.name}"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        _front_matter(metadata) + normalized + "\n",
        encoding="utf-8",
    )
    return output_path


def _load_legal_manifest() -> dict[str, dict[str, Any]]:
    manifest_path = LANDING_DIR / "legal" / "manifest.json"
    if not manifest_path.is_file():
        return {}
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"Invalid legal manifest {manifest_path}: {exc}") from exc
    if not isinstance(payload, list):
        raise ValueError(f"Legal manifest must contain a JSON list: {manifest_path}")
    return {
        str(item.get("local_file")): item
        for item in payload
        if isinstance(item, dict) and item.get("local_file")
    }


def _markitdown_text(converter: MarkItDown, filepath: Path) -> str:
    try:
        result = converter.convert(filepath)
    except Exception as exc:
        raise RuntimeError(f"MarkItDown failed for {filepath.name}: {exc}") from exc
    content = str(getattr(result, "text_content", "") or "").strip()
    if not content:
        raise ValueError(f"MarkItDown returned empty content for {filepath.name}")
    return content


def convert_legal_docs() -> list[Path]:
    """Convert every legal PDF/DOCX to Markdown with provenance metadata."""
    legal_dir = LANDING_DIR / "legal"
    output_dir = OUTPUT_DIR / "legal"
    output_dir.mkdir(parents=True, exist_ok=True)
    if not legal_dir.is_dir():
        raise FileNotFoundError(f"Missing input directory: {legal_dir}")

    input_files = sorted(
        filepath
        for filepath in legal_dir.iterdir()
        if filepath.is_file() and filepath.suffix.lower() in LEGAL_EXTENSIONS
    )
    if not input_files:
        raise FileNotFoundError(f"No PDF/DOCX legal documents found in {legal_dir}")

    manifest = _load_legal_manifest()
    converter = MarkItDown(enable_builtins=True)
    converted: list[Path] = []
    failures: list[str] = []

    for filepath in input_files:
        print(f"Converting legal document: {filepath.name}")
        try:
            source_metadata = manifest.get(filepath.name, {})
            metadata = {
                "title": source_metadata.get("title", filepath.stem.replace("-", " ").title()),
                "source_file": filepath.name,
                "source_url": source_metadata.get("url"),
                "document_type": source_metadata.get("document_type", "legal"),
                "customer_role": source_metadata.get("customer_role", "both"),
                "collected_at": source_metadata.get("date_collected"),
                "converted_at": datetime.now(timezone.utc).isoformat(),
                "sha256": _sha256(filepath),
            }
            output_path = output_dir / f"{filepath.stem}.md"
            converted.append(
                _write_markdown(output_path, metadata, _markitdown_text(converter, filepath))
            )
            print(f"  Saved: {output_path}")
        except Exception as exc:
            failures.append(f"{filepath.name}: {exc}")
            print(f"  Failed: {exc}")

    if failures:
        raise RuntimeError("Legal conversion failures:\n- " + "\n- ".join(failures))
    return converted


def _convert_news_json(filepath: Path) -> tuple[dict[str, Any], str]:
    try:
        data = json.loads(filepath.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"Invalid JSON {filepath.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {filepath.name}")
    content = str(data.get("content_markdown") or data.get("content") or "").strip()
    metadata = {
        "title": data.get("title", filepath.stem),
        "source_file": filepath.name,
        "source_url": data.get("url"),
        "document_type": "news",
        "customer_role": data.get("customer_role", "buyer"),
        "crawled_at": data.get("date_crawled"),
        "converted_at": datetime.now(timezone.utc).isoformat(),
        "source_domain": data.get("source_domain"),
        "sha256": _sha256(filepath),
    }
    return metadata, content


def _convert_news_file(converter: MarkItDown, filepath: Path) -> tuple[dict[str, Any], str]:
    if filepath.suffix.lower() == ".json":
        return _convert_news_json(filepath)

    metadata = {
        "title": filepath.stem.replace("-", " ").title(),
        "source_file": filepath.name,
        "document_type": "news",
        "customer_role": "buyer",
        "converted_at": datetime.now(timezone.utc).isoformat(),
        "sha256": _sha256(filepath),
    }
    if filepath.suffix.lower() in {".md", ".txt"}:
        content = filepath.read_text(encoding="utf-8")
    else:
        content = _markitdown_text(converter, filepath)
    return metadata, content


def convert_news_articles() -> list[Path]:
    """Convert crawled JSON/HTML/text articles to standardized Markdown."""
    news_dir = LANDING_DIR / "news"
    output_dir = OUTPUT_DIR / "news"
    output_dir.mkdir(parents=True, exist_ok=True)
    if not news_dir.is_dir():
        raise FileNotFoundError(f"Missing input directory: {news_dir}")

    input_files = sorted(
        filepath
        for filepath in news_dir.iterdir()
        if filepath.is_file() and filepath.suffix.lower() in NEWS_EXTENSIONS
    )
    if not input_files:
        raise FileNotFoundError(f"No supported news files found in {news_dir}")

    converter = MarkItDown(enable_builtins=True)
    converted: list[Path] = []
    failures: list[str] = []
    for filepath in input_files:
        print(f"Converting news article: {filepath.name}")
        try:
            metadata, content = _convert_news_file(converter, filepath)
            output_path = output_dir / f"{filepath.stem}.md"
            converted.append(_write_markdown(output_path, metadata, content))
            print(f"  Saved: {output_path}")
        except Exception as exc:
            failures.append(f"{filepath.name}: {exc}")
            print(f"  Failed: {exc}")

    if failures:
        raise RuntimeError("News conversion failures:\n- " + "\n- ".join(failures))
    return converted


def convert_all() -> list[Path]:
    """Run legal and news conversion; return all generated Markdown paths."""
    print("=" * 60)
    print("Task 3: Convert landing data to Markdown")
    print("=" * 60)
    converted = convert_legal_docs() + convert_news_articles()
    print(f"Done: {len(converted)} files written to {OUTPUT_DIR}")
    return converted


if __name__ == "__main__":
    convert_all()
