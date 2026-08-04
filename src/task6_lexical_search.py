"""
Task 6 — Lexical Search Module (BM25).

Mặc định sử dụng BM25 để tìm kiếm từ khóa trên tập tài liệu (Corpus).
"""

import json
import re
import unicodedata
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi

# Xác định đường dẫn gốc dự án (chứa thư mục data/)
BASE_DIR = Path(__file__).parent.parent
CHUNKS_FILE = BASE_DIR / "data" / "chunks.json"
STD_DIR = BASE_DIR / "data" / "standardized"

# Từ điển ánh xạ từ khóa Anh - Việt để hỗ trợ test case tiếng Anh
EN_VI_MAP = {
    "payment": "thanh toán",
    "payments": "thanh toán",
    "method": "phương thức",
    "methods": "phương thức",
    "shipping": "vận chuyển",
    "return": "trả hàng",
    "refund": "hoàn tiền",
    "policy": "chính sách"
}


def remove_accents(text: str) -> str:
    """Loại bỏ dấu tiếng Việt để fallback matching."""
    text = unicodedata.normalize('NFD', text)
    text = re.sub(r'[\u0300-\u036f]', '', text)
    return text.replace('đ', 'd').replace('Đ', 'D')


def tokenize(text: str) -> list[str]:
    """
    Tokenize văn bản tiếng Việt/Anh hỗ trợ BM25 search.
    """
    text_lower = text.lower()
    text_clean = re.sub(r'[^\w\s]', ' ', text_lower)
    
    tokens = []
    
    # 1. Ánh xạ các từ tiếng Anh phổ biến sang tiếng Việt
    words = text_clean.split()
    mapped_words = [EN_VI_MAP.get(w, w) for w in words]
    text_mapped = " ".join(mapped_words)

    # 2. Tokenize tiếng Việt bằng PyVi
    try:
        from pyvi import ViTokenizer
        vi_tokens = ViTokenizer.tokenize(text_mapped).split()
        tokens.extend(vi_tokens)
    except ImportError:
        tokens.extend(text_mapped.split())

    # 3. Thêm token không dấu
    no_accent_text = remove_accents(text_mapped)
    tokens.extend(no_accent_text.split())

    return list(set([t for t in tokens if t.strip()]))


def load_corpus() -> list[dict]:
    """
    Đọc dữ liệu corpus từ data/chunks.json hoặc quét fallback từ data/standardized/
    """
    corpus = []

    # 1. Đọc từ file data/chunks.json nếu đã có
    if CHUNKS_FILE.exists():
        with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
            corpus = json.load(f)
        return corpus

    # 2. Fallback: Nếu chưa có file JSON, tự quét các file .md trong data/standardized/
    if STD_DIR.exists():
        for file_path in STD_DIR.rglob("*.md"):
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
                paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
                for idx, p in enumerate(paragraphs):
                    corpus.append({
                        "content": p,
                        "metadata": {
                            "source": str(file_path.relative_to(BASE_DIR)),
                            "chunk_id": idx
                        }
                    })

    return corpus


# Load toàn bộ corpus vào biến toàn cục
CORPUS: list[dict] = load_corpus()
_BM25_INDEX = None


def build_bm25_index(corpus: list[dict]):
    """Xây dựng BM25 Index từ danh sách chunks."""
    if not corpus:
        return None
    tokenized_corpus = [tokenize(doc["content"]) for doc in corpus]
    return BM25Okapi(tokenized_corpus)


def lexical_search(query: str, top_k: int = 10) -> list[dict]:
    """
    Tìm kiếm từ khóa sử dụng BM25.

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả tối đa

    Returns:
        List of {
            'content': str,
            'score': float,
            'metadata': dict
        }
        Sorted by score descending.
    """
    global CORPUS, _BM25_INDEX

    if not CORPUS:
        CORPUS = load_corpus()

    if _BM25_INDEX is None and CORPUS:
        _BM25_INDEX = build_bm25_index(CORPUS)

    if not _BM25_INDEX or not CORPUS:
        return []

    tokenized_query = tokenize(query)
    if not tokenized_query:
        tokenized_query = query.lower().split()

    scores = _BM25_INDEX.get_scores(tokenized_query)

    # Sắp xếp lấy các index điểm từ cao xuống thấp
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        results.append({
            "content": CORPUS[idx]["content"],
            "score": float(scores[idx]),
            "metadata": CORPUS[idx]["metadata"]
        })

    return results


if __name__ == "__main__":
    print(f"Tổng số chunks trong CORPUS: {len(CORPUS)}")
    results = lexical_search("phương thức thanh toán shopee", top_k=5)
    print(f"Tìm thấy {len(results)} kết quả:")
    for r in results:
        print(f"[{r['score']:.3f}] {r['content'][:100]}...")