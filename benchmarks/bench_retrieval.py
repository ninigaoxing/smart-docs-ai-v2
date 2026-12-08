r"""测量 50 片段文档的冷、热语义检索耗时，只测检索，不调用问答模型。

用法：在项目根目录运行
    .\.venv\Scripts\python.exe -B -X utf8 benchmarks\bench_retrieval.py
"""

import argparse
import asyncio
import os
import statistics
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import pymupdf
from httpx import ASGITransport, AsyncClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import app

TARGET_CHARS = 21000  # 500 字符切片、420 字符步长，正好 50 片
CHARS_PER_LINE = 148


def build_document():
    parts = []
    length = 0
    index = 0
    while length < TARGET_CHARS:
        part = f"第{index}条：退款申请需在签收后七天内提交，逾期不予受理。"
        parts.append(part)
        length += len(part)
        index += 1
    text = "".join(parts)[:TARGET_CHARS]

    with pymupdf.open() as pdf:
        page = pdf.new_page(width=595, height=842)
        for start in range(0, len(text), CHARS_PER_LINE):
            page.insert_text(
                (10, 20 + (start // CHARS_PER_LINE) * 5),
                text[start : start + CHARS_PER_LINE],
                fontsize=4,
                fontname="china-s",
            )
        return pdf.tobytes()


async def measure(runs):
    os.environ.setdefault("SMARTDOCS_LLM_URL", "http://127.0.0.1:11434/v1/chat/completions")
    os.environ.setdefault("SMARTDOCS_LLM_MODEL", "qwen2.5:1.5b")
    os.environ.setdefault("SMARTDOCS_LLM_API_KEY", "")

    content = build_document()
    temp_root = Path(__file__).resolve().parents[1] / "workspace_files" / "tmp"
    temp_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=temp_root) as folder:
        os.environ["SMARTDOCS_DATABASE_PATH"] = str(Path(folder) / "bench.sqlite3")
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver", timeout=120
        ) as client:
            saved = await client.post(
                "/library", files={"file": ("bench.pdf", content, "application/pdf")}
            )
            document_id = saved.json()["document_id"]
            route = f"/library/{document_id}/query"
            fields = {"query": "退款期限", "semantic_search": "true"}

            timings = []
            chunks = None
            for _ in range(runs + 1):
                start = perf_counter()
                reply = await client.post(route, data=fields)
                timings.append(perf_counter() - start)
                body = reply.json()
                if reply.status_code != 200:
                    raise SystemExit(f"请求失败：HTTP {reply.status_code} {body}")
                if chunks is None:
                    chunks = len(body.get("chunks", []))

    warm = timings[1:]
    print(f"片段数: {chunks}")
    print(f"冷查询（含全部片段嵌入）: {timings[0]:.3f} 秒")
    print(f"热查询 {len(warm)} 次: " + ", ".join(f"{value:.3f}" for value in warm))
    print(f"热查询中位数: {statistics.median(warm):.3f} 秒")


def main():
    parser = argparse.ArgumentParser(description="测量 50 片段文档的语义检索耗时。")
    parser.add_argument("--runs", type=int, default=6, help="热查询次数，默认 6")
    args = parser.parse_args()
    asyncio.run(measure(max(args.runs, 1)))


if __name__ == "__main__":
    main()
