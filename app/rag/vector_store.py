"""Qdrant 集合、alias、幂等 upsert 与密集检索。

数据流：片段 + 向量 → ``make_point``（uuid5 稳定 id）→ ``upsert_points`` → Qdrant。
"""

import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    CreateAlias,
    CreateAliasOperation,
    DeleteAlias,
    DeleteAliasOperation,
    Distance,
    PointStruct,
    VectorParams,
)

from .chunking import chunk_digest

# 固定命名空间，保证同样的文档/片段/内容在不同时间生成同一个 point id。
NAMESPACE = uuid.uuid5(uuid.NAMESPACE_DNS, "smartdocs.ai")


def make_client(settings, *, location=None, path=None):
    """``location=":memory:"`` 用于测试；``path`` 用于本地持久化；否则连 HTTP 服务。"""
    if location == ":memory:":
        return QdrantClient(location=":memory:")
    if path:
        return QdrantClient(path=path)
    return QdrantClient(url=settings.qdrant_url)


def ensure_collection(client, settings, *, create_alias=True):
    """确保集合存在（1024 维 cosine），并尽量把 alias 指向它。

    返回 alias 是否已确认指向目标集合；``:memory:`` 本地模式不支持 alias，
    会返回 False，调用方可以据此提示（而不是把它当成失败）。
    """
    names = {collection.name for collection in client.get_collections().collections}
    if settings.qdrant_collection not in names:
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(
                size=settings.embedding_dim, distance=Distance.COSINE
            ),
        )
    if not create_alias:
        return False
    try:
        aliases = {
            alias.alias_name: alias.collection_name
            for alias in client.get_aliases().aliases
        }
        if aliases.get(settings.qdrant_alias) != settings.qdrant_collection:
            operations = []
            if settings.qdrant_alias in aliases:
                operations.append(
                    DeleteAliasOperation(
                        delete_alias=DeleteAlias(alias_name=settings.qdrant_alias)
                    )
                )
            operations.append(
                CreateAliasOperation(
                    create_alias=CreateAlias(
                        collection_name=settings.qdrant_collection,
                        alias_name=settings.qdrant_alias,
                    )
                )
            )
            client.update_collection_aliases(change_aliases_operations=operations)
        aliases = {
            alias.alias_name: alias.collection_name
            for alias in client.get_aliases().aliases
        }
        return aliases.get(settings.qdrant_alias) == settings.qdrant_collection
    except Exception:
        # :memory: 本地模式不支持 alias；服务端正常时会返回 True。
        return False


def point_id(document_id, chunk_index, content_hash):
    """同样的文档、片段序号和内容 → 同一个 uuid；重复 reindex 不会产生重复点。"""
    return str(uuid.uuid5(NAMESPACE, f"{document_id}:{chunk_index}:{content_hash}"))


def make_point(document_id, filename, chunk, vector):
    digest = chunk.get("content_hash") or chunk_digest(chunk["text"])
    return PointStruct(
        id=point_id(document_id, chunk["chunk_index"], digest),
        vector=vector,
        payload={
            "document_id": document_id,
            "filename": filename,
            "page": chunk["page"],
            "chunk_index": chunk["chunk_index"],
            "text": chunk["text"],
            "content_hash": digest,
        },
    )


def upsert_points(client, collection, points):
    if not points:
        return
    client.upsert(collection_name=collection, points=points, wait=True)


def search_dense(client, collection, vector, limit=30, query_filter=None):
    response = client.query_points(
        collection_name=collection,
        query=vector,
        limit=limit,
        with_payload=True,
        query_filter=query_filter,
    )
    return list(response.points)


def scroll_all(client, collection, *, limit=256):
    points = []
    offset = None
    while True:
        batch, offset = client.scroll(
            collection_name=collection,
            limit=limit,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        points.extend(batch)
        if offset is None:
            break
    return points


def delete_ids(client, collection, ids):
    ids = list(ids)
    if ids:
        client.delete(collection_name=collection, points_selector=ids)
