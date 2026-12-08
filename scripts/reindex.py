"""从 SQLite 文档库重建 Qdrant 索引（幂等）。

用法：
    python scripts/reindex.py              # 只 upsert
    python scripts/reindex.py --prune      # 同时删除 SQLite 中已不存在的文档点

数据流：SQLite documents → chunk_pages → Ollama 嵌入 → PointStruct → Qdrant upsert。
point id = uuid5(document_id, chunk_index, content_hash)，重复执行不会产生重复点。
"""

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402

import document_store  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.rag.chunking import chunk_pages  # noqa: E402
from app.rag.embedding import embed_texts  # noqa: E402
from app.rag.vector_store import (  # noqa: E402
    delete_ids,
    ensure_collection,
    make_client,
    make_point,
    scroll_all,
    upsert_points,
)


async def reindex(prune=False):
    settings = get_settings()
    client = make_client(settings)
    alias_ok = ensure_collection(client, settings)
    if alias_ok:
        print(f"alias：{settings.qdrant_alias} -> {settings.qdrant_collection}")
    else:
        print(f"提示：alias {settings.qdrant_alias} 未确认（本地 :memory: 模式不支持）")

    entries = document_store.list_documents()
    print(f"文档数：{len(entries)}；集合：{settings.qdrant_collection}")

    total = 0
    current_ids = set()
    async with httpx.AsyncClient() as http:
        for entry in entries:
            document = document_store.load_document(entry["document_id"])
            if document is None:
                continue
            chunks = chunk_pages(document["pages"])
            if not chunks:
                print(f"  跳过 {entry['filename']}：没有可提取正文")
                continue
            vectors = await embed_texts(
                [chunk["text"] for chunk in chunks], settings=settings, client=http
            )
            points = [
                make_point(entry["document_id"], document["filename"], chunk, vector)
                for chunk, vector in zip(chunks, vectors)
            ]
            upsert_points(client, settings.qdrant_collection, points)
            current_ids.update(str(point.id) for point in points)
            total += len(points)
            print(f"  {entry['filename']}：{len(points)} 个片段")

    if prune:
        stale = [
            point.id
            for point in scroll_all(client, settings.qdrant_collection)
            if str(point.id) not in current_ids
        ]
        delete_ids(client, settings.qdrant_collection, stale)
        print(f"  清理已删除文档的点：{len(stale)} 个")

    count = client.count(collection_name=settings.qdrant_collection).count
    print(f"完成：本次写入 {total} 个片段；集合当前共 {count} 个点。")
    return 0


def main():
    parser = argparse.ArgumentParser(description="从 SQLite 重建 Qdrant 索引（幂等）。")
    parser.add_argument(
        "--prune", action="store_true", help="删除 SQLite 中已不存在的文档点"
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(reindex(prune=args.prune)))


if __name__ == "__main__":
    main()
