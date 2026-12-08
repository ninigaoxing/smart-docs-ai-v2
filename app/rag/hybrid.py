"""RRF（Reciprocal Rank Fusion）融合多个排名。

数据流：多个“按相关度排序的条目列表” → ``reciprocal_rank_fusion`` → 融合排序结果。
每个条目必须带唯一的 ``id``，两条排名里相同 ``id`` 会合并到同一条。
"""


def reciprocal_rank_fusion(rankings, *, k=60, limit=None):
    """经典 RRF：score = Σ 1 / (k + rank)。rank 从 0 开始计。"""
    scores = {}
    items = {}
    for ranking in rankings:
        for position, item in enumerate(ranking):
            key = item["id"]
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + position + 1)
            items[key] = item
    merged = sorted(items.values(), key=lambda item: scores[item["id"]], reverse=True)
    for item in merged:
        item["rrf_score"] = scores[item["id"]]
    if limit is not None:
        merged = merged[:limit]
    return merged


def dense_items(scored_points):
    """把 Qdrant 的 ScoredPoint 转成融合用的条目。"""
    items = []
    for point in scored_points:
        payload = point.payload or {}
        items.append(
            {
                "id": str(point.id),
                "document_id": payload.get("document_id"),
                "filename": payload.get("filename"),
                "page": payload.get("page"),
                "chunk_index": payload.get("chunk_index"),
                "text": payload.get("text", ""),
                "dense_score": float(point.score),
            }
        )
    return items


def bm25_items(hits):
    """把 BM25 命中转成融合用的条目；id 与向量点一致，才能和 dense 合并。"""
    from .chunking import chunk_digest
    from .vector_store import point_id

    items = []
    for hit in hits:
        chunk = hit["chunk"]
        digest = chunk.get("content_hash") or chunk_digest(chunk["text"])
        items.append(
            {
                "id": point_id(chunk["document_id"], chunk["chunk_index"], digest),
                "document_id": chunk["document_id"],
                "filename": chunk.get("filename"),
                "page": chunk.get("page"),
                "chunk_index": chunk["chunk_index"],
                "text": chunk["text"],
                "bm25_score": float(hit["score"]),
            }
        )
    return items
