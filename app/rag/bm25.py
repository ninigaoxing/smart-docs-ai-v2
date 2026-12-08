"""BM25 检索：jieba 分词，失败时回退字符 bigram。

数据流：片段列表 → ``BM25Index`` → ``search(query)`` → 按 BM25 分数排序的片段。
"""

import re

from rank_bm25 import BM25Okapi

try:  # jieba 是可选依赖：缺失时自动降级为字符 bigram
    import jieba

    JIEBA_AVAILABLE = True
except Exception:  # pragma: no cover - 环境异常时走降级分支
    JIEBA_AVAILABLE = False


def tokenize(text):
    """jieba 分词；不可用或切分结果为空时退回字符 bigram。"""
    text = (text or "").strip()
    if not text:
        return []
    if JIEBA_AVAILABLE:
        try:
            # 统一转小写，避免 How/refunds 与 Refunds 因大小写不同而漏检。
            tokens = [
                token.strip().casefold() for token in jieba.cut(text) if token.strip()
            ]
            if tokens:
                return tokens
        except Exception:
            pass
    cleaned = re.sub(r"\s+", "", text.casefold())
    if len(cleaned) < 2:
        return list(cleaned)
    return [cleaned[i:i + 2] for i in range(len(cleaned) - 1)]


class BM25Index:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.tokens = [tokenize(chunk.get("text", "")) for chunk in self.chunks]
        self.bm25 = BM25Okapi(self.tokens) if any(self.tokens) else None

    def search(self, query, limit=30):
        if self.bm25 is None or not self.chunks:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)
        results = []
        for position, index in enumerate(ranked):
            if scores[index] <= 0:
                continue
            results.append(
                {
                    "chunk": self.chunks[index],
                    "score": float(scores[index]),
                    "rank": len(results) + 1,
                }
            )
            if len(results) >= limit:
                break
        return results
