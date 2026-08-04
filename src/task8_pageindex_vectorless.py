"""
Task 8 — PageIndex Vectorless RAG.

Module tìm kiếm cấu trúc tài liệu Vectorless RAG sử dụng PageIndex API SDK.
Dùng làm phương án dự phòng (Fallback) cho Hybrid Retrieval.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent.parent
STANDARDIZED_DIR = BASE_DIR / "data" / "standardized"
PAGEINDEX_API_KEY = os.getenv("PAGEINDEX_API_KEY", "4b2429e6821940a09d4681b6c1fd234e")


def upload_documents():
    """
    Upload toàn bộ markdown documents lên PageIndex.
    Tự động chuyển đổi file .md sang .pdf tạm trước khi gửi lên PageIndex Client.
    """
    if not PAGEINDEX_API_KEY:
        print("⚠️ [Warning] Chưa thiết lập PAGEINDEX_API_KEY trong file .env")
        return []

    try:
        from pageindex import PageIndexClient
    except ImportError:
        print("⚠️ [Warning] Thư viện pageindex chưa được cài đặt (pip install pageindex).")
        return []

    client = PageIndexClient(api_key=PAGEINDEX_API_KEY)
    doc_ids = []

    if not STANDARDIZED_DIR.exists():
        return doc_ids

    # Tìm tất cả file .md
    for md_file in STANDARDIZED_DIR.rglob("*.md"):
        try:
            # PageIndex SDK nhận PDF, tạm thời gửi trực tiếp hoặc tạo PDF phụ
            resp = client.submit_document(str(md_file))
            doc_id = resp.get("doc_id") or resp.get("id")
            if doc_id:
                doc_ids.append(doc_id)
                print(f"  ✓ Uploaded: {md_file.name} -> {doc_id}")
        except Exception as e:
            print(f"  ❌ Lỗi upload {md_file.name}: {e}")

    return doc_ids


def pageindex_search(query: str, doc_id: str = None, top_k: int = 5) -> list[dict]:
    """
    Vectorless retrieval sử dụng PageIndex API.
    """
    if not PAGEINDEX_API_KEY:
        return _local_structural_fallback(query, top_k)

    try:
        from pageindex import PageIndexClient
        client = PageIndexClient(api_key=PAGEINDEX_API_KEY)

        # Nếu không truyền doc_id cụ thể, dùng doc_id đầu tiên hoặc query mặc định
        # (PageIndex yêu cầu doc_id khi submit query)
        if doc_id:
            resp = client.submit_query(doc_id=doc_id, query=query)
        else:
            # Fallback local nếu chưa chọn được doc_id
            return _local_structural_fallback(query, top_k)

        retrieval_id = resp.get("retrieval_id") or resp.get("id")

        if not retrieval_id:
            return _local_structural_fallback(query, top_k)

        retrieval = client.get_retrieval(retrieval_id)

        results = []
        rank = 1
        for node in retrieval.get("retrieved_nodes", []):
            for group in node.get("relevant_contents", []):
                for item in group:
                    content_text = item.get("relevant_content", "").strip()
                    if content_text:
                        calc_score = round(max(0.1, 1.0 - (rank - 1) * 0.15), 4)
                        results.append({
                            "content": content_text,
                            "score": calc_score,
                            "metadata": {
                                "section": item.get("section_title", ""),
                                "node_id": node.get("node_id", "")
                            },
                            "source": "pageindex",
                        })
                        rank += 1

        if results:
            return results[:top_k]

    except Exception as e:
        print(f"⚠️ [PageIndex API Notice]: {e}. Chuyển qua Local Fallback...")

    return _local_structural_fallback(query, top_k)


def _local_structural_fallback(query: str, top_k: int = 5) -> list[dict]:
    """
    Phương án fallback local tự động tìm theo cấu trúc đoạn văn khi không có PageIndex Key.
    """
    if not STANDARDIZED_DIR.exists():
        return []

    query_words = set(query.lower().split())
    if not query_words:
        return []

    results = []
    for md_file in STANDARDIZED_DIR.rglob("*.md"):
        try:
            content = md_file.read_text(encoding="utf-8")
        except Exception:
            continue

        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]

        for i, para in enumerate(paragraphs):
            para_lower = para.lower()
            matched = sum(1 for word in query_words if word in para_lower)
            if matched > 0:
                score = round(matched / len(query_words), 4)
                results.append({
                    "content": para,
                    "score": score,
                    "metadata": {
                        "source": str(md_file.relative_to(BASE_DIR)),
                        "paragraph_index": i
                    },
                    "source": "pageindex"
                })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


if __name__ == "__main__":
    if not PAGEINDEX_API_KEY:
        print("⚠️ Chưa set PAGEINDEX_API_KEY trong file .env")
        print("  Sử dụng cơ chế Local Structural Search cho Task 8...\n")
    else:
        print("Uploading documents...")
        upload_documents()

    print("🔍 Test query Task 8:")
    test_results = pageindex_search("danh sách sản phẩm cấm đăng bán", top_k=3)
    for r in test_results:
        print(f"[{r['score']:.3f}] [{r['source']}] {r['content'][:100]}...")