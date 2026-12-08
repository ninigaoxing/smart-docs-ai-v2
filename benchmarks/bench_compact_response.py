r"""测量长文档问答的完整响应与精简响应体积，确认压缩比。

用法：在项目根目录运行
    .\.venv\Scripts\python.exe -B -X utf8 benchmarks\bench_compact_response.py
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import pymupdf
from httpx import ASGITransport, AsyncClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import app

CHARS_PER_LINE = 110
LINES = 15


def page_text(page, limit):
    head = f"第{page}页售后条款。"
    rule = "商品可在签收后七天内寄回，逾期不予受理。"
    filler = "本条为通用条款，适用于全部商品与订单，具体以订单页面为准。"
    text = head
    while len(text) < limit - len(rule):
        text += filler
    return (text + rule)[:limit]


def build_document(pages):
    limit = CHARS_PER_LINE * LINES
    with pymupdf.open() as pdf:
        for page in range(1, pages + 1):
            current = pdf.new_page(width=595, height=842)
            text = page_text(page, limit)
            for index in range(0, len(text), CHARS_PER_LINE):
                current.insert_text(
                    (10, 20 + (index // CHARS_PER_LINE) * 6),
                    text[index : index + CHARS_PER_LINE],
                    fontsize=5,
                    fontname="china-s",
                )
        return pdf.tobytes()


async def measure(pages, question):
    os.environ.setdefault("SMARTDOCS_LLM_URL", "http://127.0.0.1:11434/v1/chat/completions")
    os.environ.setdefault("SMARTDOCS_LLM_MODEL", "qwen2.5:1.5b")
    os.environ.setdefault("SMARTDOCS_LLM_API_KEY", "")

    content = build_document(pages)
    print(f"PDF: {len(content):,} 字节，{pages} 页")

    temp_root = Path(__file__).resolve().parents[1] / "workspace_files" / "tmp"
    temp_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=temp_root) as folder:
        os.environ["SMARTDOCS_DATABASE_PATH"] = str(Path(folder) / "compact.sqlite3")
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver", timeout=300
        ) as client:
            saved = await client.post(
                "/library", files={"file": ("long.pdf", content, "application/pdf")}
            )
            document_id = saved.json()["document_id"]
            route = f"/library/{document_id}/query"
            fields = {"question": question, "semantic_search": "true"}

            start = perf_counter()
            full_reply = await client.post(route, data=fields)
            elapsed = perf_counter() - start
            compact_reply = await client.post(route, data={**fields, "compact_response": "true"})

    full = full_reply.json()
    compact = compact_reply.json()
    full_bytes = len(full_reply.content)
    compact_bytes = len(compact_reply.content)
    print(f"首次问答耗时: {elapsed:.1f} 秒")
    print(f"完整响应: {full_bytes:,} 字节")
    print(f"精简响应: {compact_bytes:,} 字节")
    print(f"减少: {(1 - compact_bytes / full_bytes) * 100:.2f}%")
    print(f"片段数: {len(full.get('chunks', []))}，页数: {len(full.get('pages', []))}")
    print(f"引用: {full.get('citations')} / {compact.get('citations')}")
    print(f"精简后页数: {len(compact.get('pages', []))}，含 chunks: {'chunks' in compact}")
    print(f"答案一致: {full.get('answer') == compact.get('answer')}")
    print(f"答案: {full.get('answer')}")


def main():
    parser = argparse.ArgumentParser(description="测量长文档问答的响应体积。")
    parser.add_argument("--pages", type=int, default=120, help="生成页数，默认 120")
    parser.add_argument("--question", default="商品签收后几天内可以寄回？", help="提问内容")
    args = parser.parse_args()
    asyncio.run(measure(args.pages, args.question))


if __name__ == "__main__":
    main()
