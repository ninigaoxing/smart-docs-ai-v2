import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path


DEFAULT_DATABASE = Path(__file__).resolve().parent / "workspace_files" / "data" / "library.sqlite3"


def connect():
    path = Path(os.getenv("SMARTDOCS_DATABASE_PATH") or DEFAULT_DATABASE)
    path.parent.mkdir(parents=True, exist_ok=True)
    database = sqlite3.connect(path)
    database.row_factory = sqlite3.Row
    database.execute("PRAGMA foreign_keys = ON")
    return database


def ensure_schema(database):
    database.execute(
        """
        CREATE TABLE IF NOT EXISTS documents (
            document_id INTEGER PRIMARY KEY,
            filename TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            pages_json TEXT NOT NULL
        )
        """
    )


def ensure_id_sequence(database):
    database.execute(
        """
        CREATE TABLE IF NOT EXISTS document_id_sequence (
            singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
            last_id INTEGER NOT NULL
        )
        """
    )
    # 旧数据库已有文档时，从现有最大 ID 接续。
    database.execute(
        """
        INSERT OR IGNORE INTO document_id_sequence (singleton, last_id)
        SELECT 1, COALESCE(MAX(document_id), 0) FROM documents
        """
    )


def ensure_upload_keys(database):
    database.execute(
        """
        CREATE TABLE IF NOT EXISTS document_upload_keys (
            document_id INTEGER PRIMARY KEY REFERENCES documents(document_id) ON DELETE CASCADE,
            filename TEXT NOT NULL,
            digest TEXT NOT NULL,
            UNIQUE (filename, digest)
        )
        """
    )


def existing_upload_id(database, filename, digest):
    row = database.execute(
        "SELECT document_id FROM document_upload_keys WHERE filename = ? AND digest = ?",
        (filename, digest),
    ).fetchone()
    return row["document_id"] if row else None


def find_uploaded_document(filename, digest):
    with closing(connect()) as database:
        ensure_schema(database)
        ensure_upload_keys(database)
        return existing_upload_id(database, filename, digest)


def save_document(document, digest):
    pages_json = json.dumps(document["pages"], ensure_ascii=False)
    with closing(connect()) as database, database:
        ensure_schema(database)
        ensure_upload_keys(database)
        ensure_id_sequence(database)
        # 在写事务内再查一次，避免并发上传把同一文件保存两份。
        existing_id = existing_upload_id(database, document["filename"], digest)
        if existing_id is not None:
            return existing_id, False
        document_id = database.execute(
            "UPDATE document_id_sequence SET last_id = last_id + 1 WHERE singleton = 1 RETURNING last_id"
        ).fetchone()["last_id"]
        database.execute(
            "INSERT INTO documents (document_id, filename, size_bytes, pages_json) VALUES (?, ?, ?, ?)",
            (document_id, document["filename"], document["size_bytes"], pages_json),
        )
        database.execute(
            "INSERT INTO document_upload_keys (document_id, filename, digest) VALUES (?, ?, ?)",
            (document_id, document["filename"], digest),
        )
        return document_id, True


def list_documents():
    with closing(connect()) as database:
        ensure_schema(database)
        rows = database.execute(
            "SELECT document_id, filename, size_bytes FROM documents ORDER BY document_id DESC"
        )
        return [dict(row) for row in rows]


def load_document(document_id):
    with closing(connect()) as database:
        ensure_schema(database)
        row = database.execute(
            "SELECT filename, size_bytes, pages_json FROM documents WHERE document_id = ?",
            (document_id,),
        ).fetchone()
    if row is None:
        return None
    return {
        "filename": row["filename"],
        "size_bytes": row["size_bytes"],
        "pages": json.loads(row["pages_json"]),
    }


def ensure_embedding_schema(database):
    database.execute(
        """
        CREATE TABLE IF NOT EXISTS document_embeddings (
            document_id INTEGER PRIMARY KEY REFERENCES documents(document_id),
            cache_key TEXT NOT NULL,
            vectors_json TEXT NOT NULL
        )
        """
    )


def delete_document(document_id):
    with closing(connect()) as database, database:
        ensure_schema(database)
        ensure_embedding_schema(database)
        ensure_id_sequence(database)
        database.execute("DELETE FROM document_embeddings WHERE document_id = ?", (document_id,))
        deleted = database.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
        return deleted.rowcount == 1


def load_embeddings(document_id, cache_key):
    with closing(connect()) as database:
        ensure_embedding_schema(database)
        row = database.execute(
            "SELECT vectors_json FROM document_embeddings WHERE document_id = ? AND cache_key = ?",
            (document_id, cache_key),
        ).fetchone()
    if row is None:
        return None
    try:
        vectors = json.loads(row["vectors_json"])
    except (ValueError, TypeError):
        return None
    if not isinstance(vectors, list) or not vectors or not isinstance(vectors[0], list):
        return None

    dimensions = len(vectors[0])
    if not dimensions:
        return None
    for vector in vectors:
        if not isinstance(vector, list) or len(vector) != dimensions:
            return None
        # Ollama 返回单位向量，每个分量是有限数值，范围近似为 [-1, 1]。
        if any(type(value) not in (int, float) or not -1.001 <= value <= 1.001 for value in vector):
            return None
    return vectors


def save_embeddings(document_id, cache_key, vectors):
    vectors_json = json.dumps(vectors, separators=(",", ":"), allow_nan=False)
    with closing(connect()) as database, database:
        ensure_embedding_schema(database)
        database.execute(
            """
            INSERT INTO document_embeddings (document_id, cache_key, vectors_json)
            SELECT document_id, ?, ? FROM documents WHERE document_id = ?
            ON CONFLICT (document_id) DO UPDATE SET
                cache_key = excluded.cache_key, vectors_json = excluded.vectors_json
            """,
            (cache_key, vectors_json, document_id),
        )
