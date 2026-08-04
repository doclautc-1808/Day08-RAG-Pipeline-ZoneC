"""
Task 6 — Lexical Search Module (BM25).

Mặc định sử dụng BM25.
"""

import json
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi

# Thử dùng pyvi để tách từ tiếng Việt tốt hơn, nếu chưa cài thì fallback dùng split()
try:
    from pyvi import ViTokenizer
    def tokenize(text: str) -> list[str]:
        return ViTokenizer.tokenize(text.lower()).split()
except ImportError:
    def tokenize(text: str) -> list[str]:
        return text.lower().split()


def load_corpus() -> list[dict]:
    """
    Load corpus từ file data/chunks.json (Trường hợp 2).
    Nếu chưa có file JSON, tự đọc từ data/standardized/
    """
    chunks_file = Path("data/chunks.json")
    corpus = []

    # 1. Đọc từ file data/chunks.json nếu đã có
    if chunks_file.exists():
        with open(chunks_file, "r", encoding="utf-8") as f:
            corpus = json.load(f)
        return corpus

    # 2. Fallback: Nếu Task 4 chưa lưu file JSON, tự quét các file .md trong data/standardized/
    std_dir = Path("data/standardized")
    if std_dir.exists():
        for file_path in std_dir.rglob("*.md"):
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
                # Split đơn giản theo đoạn văn
                paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
                for idx, p in enumerate(paragraphs):
                    corpus.append({
                        "content": p,
                        "metadata": {
                            "source": str(file_path),
                            "chunk_id": idx
                        }
                    })

    return corpus


# Load toàn bộ corpus vào biến toàn cục theo đúng template đề bài
CORPUS: list[dict] = load_corpus()

# Xây dựng index BM25 ngay khi import module (nếu CORPUS không rỗng)
_BM25_INDEX = None


def build_bm25_index(corpus: list[dict]):
    """
    Xây dựng BM25 index từ corpus.

    Args:
        corpus: List of {'content': str, 'metadata': dict}
    """
    if not corpus:
        return None

    # Tokenize corpus
    tokenized_corpus = [tokenize(doc["content"]) for doc in corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25


def lexical_search(query: str, top_k: int = 10) -> list[dict]:
    """
    Tìm kiếm từ khóa sử dụng BM25.

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả tối đa

    Returns:
        List of {
            'content': str,
            'score': float,      # BM25 score
            'metadata': dict
        }
        Sorted by score descending.
    """
    global CORPUS, _BM25_INDEX

    # Reload corpus nếu trước đó rỗng (trường hợp file chunks.json được ghi sau)
    if not CORPUS:
        CORPUS = load_corpus()

    # Tạo index nếu chưa khởi tạo
    if _BM25_INDEX is None and CORPUS:
        _BM25_INDEX = build_bm25_index(CORPUS)

    if not _BM25_INDEX or not CORPUS:
        return []

    # Tokenize câu query
    tokenized_query = tokenize(query)

    # Tính score BM25
    scores = _BM25_INDEX.get_scores(tokenized_query)

    # Sắp xếp và lấy top_k indices theo thứ tự giảm dần
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        # Lấy các kết quả có điểm > 0 (hoặc trả về top_k kết quả cao nhất)
        if scores[idx] > 0:
            results.append({
                "content": CORPUS[idx]["content"],
                "score": float(scores[idx]),
                "metadata": CORPUS[idx]["metadata"]
            })

    return results


if __name__ == "__main__":
    # Test chạy thử module
    print(f"Tổng số chunks trong CORPUS: {len(CORPUS)}")
    results = lexical_search("phương thức thanh toán shopee", top_k=5)
    print(f"Tìm thấy {len(results)} kết quả:")
    for r in results:
        print(f"[{r['score']:.3f}] {r['content'][:100]}...")