"""按页切片，沿用旧版 500 字符 / 80 重叠规则。

数据流：``document["pages"]`` → ``chunk_pages()`` → ``[{"page", "text", "chunk_index"}, ...]``
``chunk_index`` 在整篇文档内递增，用来生成稳定的向量点 id。
"""

import hashlib

CHUNK_SIZE = 500
CHUNK_OVERLAP = 80


def chunk_pages(pages, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """把逐页正文切成带页码的片段；空白片段会被跳过。"""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("切片参数不合法：需要 size > 0 且 0 <= overlap < size")
    step = size - overlap
    chunks = []
    index = 0
    for page in pages:
        text = (page.get("text") or "").strip()
        for start in range(0, len(text), step):
            piece = text[start:start + size].strip()
            if piece:
                chunks.append({"page": page["page"], "text": piece, "chunk_index": index})
                index += 1
            if start + size >= len(text):
                break
    return chunks


def chunk_digest(text):
    """片段内容摘要，用于幂等 upsert 的 point id。"""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()
