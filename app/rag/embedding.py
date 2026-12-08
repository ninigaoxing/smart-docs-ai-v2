"""通过本机 Ollama 批量嵌入，并校验向量维度。

数据流：文本列表 → ``/api/embed`` → 与 ``embedding_dim`` 一致的向量列表。
"""

import httpx

from ..config import get_settings

DEFAULT_BATCH_SIZE = 32

# 与旧版语义检索保持一致：任务说明只加在查询上，PDF 片段保持原文。
QUERY_INSTRUCTION = (
    "Instruct: Given a question, retrieve passages that contain the answer.\n"
    "Query:"
)


def query_text(query):
    """给检索查询加上任务说明。"""
    return f"{QUERY_INSTRUCTION}{query}"


async def embed_query(query, *, settings=None, client=None):
    """把单个查询转成向量（带检索说明）。"""
    vector, = await embed_texts([query_text(query)], settings=settings, client=client)
    return vector


async def embed_texts(texts, *, settings=None, client=None, batch_size=DEFAULT_BATCH_SIZE):
    """把一组文本转成向量。传入 ``client`` 可复用现有连接池。"""
    settings = settings or get_settings()
    texts = list(texts)
    if not texts:
        return []
    url = settings.ollama_url.rstrip("/") + "/api/embed"
    if client is None:
        async with httpx.AsyncClient(timeout=120) as own_client:
            return await _embed_in_batches(own_client, url, settings, texts, batch_size)
    return await _embed_in_batches(client, url, settings, texts, batch_size)


async def _embed_in_batches(client, url, settings, texts, batch_size):
    vectors = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        response = await client.post(
            url, json={"model": settings.embedding_model, "input": batch}
        )
        response.raise_for_status()
        payload = response.json()
        embeddings = payload.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(batch):
            raise ValueError("嵌入服务返回的向量数量与输入不一致")
        for vector in embeddings:
            actual = len(vector) if isinstance(vector, list) else "未知"
            if not isinstance(vector, list) or actual != settings.embedding_dim:
                raise ValueError(
                    f"嵌入维度不符：期望 {settings.embedding_dim}，实际 {actual}"
                )
        vectors.extend(embeddings)
    return vectors
