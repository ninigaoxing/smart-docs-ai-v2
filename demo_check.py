r"""冷启动演示复测：独立端口、全新数据库，按 README 的演示顺序走一遍。

用法：在项目根目录运行
    .\.venv\Scripts\python.exe -B -X utf8 demo_check.py
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import uvicorn

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "workspace_files" / "output"
results = []


def check(name, ok, detail=""):
    results.append((name, ok))
    print(f"{'PASS' if ok else 'FAIL'} {name}" + (f": {detail}" if detail else ""))


async def run_checks(base):
    async with httpx.AsyncClient(base_url=base, timeout=300) as client:
        page = await client.get("/app")
        check(
            "/app 返回 HTML",
            page.status_code == 200 and "text/html" in page.headers.get("content-type", ""),
        )

        library = (await client.get("/library")).json()
        check("新库为空", library == {"documents": []}, str(library))

        english = (await client.post(
            "/library",
            files={"file": ("demo.pdf", (OUTPUT / "demo.pdf").read_bytes(), "application/pdf")},
        )).json()
        chinese = (await client.post(
            "/library",
            files={"file": (
                "smartdocs-semantic-demo.pdf",
                (OUTPUT / "smartdocs-semantic-demo.pdf").read_bytes(),
                "application/pdf",
            )},
        )).json()
        check(
            "两份样例入库",
            isinstance(english.get("document_id"), int) and isinstance(chinese.get("document_id"), int),
        )

        documents = (await client.get("/library")).json()["documents"]
        check("列表有两份", len(documents) == 2, str([item["filename"] for item in documents]))

        refund = (await client.post(
            f"/library/{english['document_id']}/query",
            data={"question": "How many days do customers have to request a refund?", "semantic_search": "true"},
        )).json()
        check(
            "英文退款",
            refund.get("citations") == [2] and "14" in refund.get("answer", ""),
            f"citations={refund.get('citations')} answer={refund.get('answer')}",
        )

        cjk = (await client.post(
            f"/library/{chinese['document_id']}/query",
            data={"query": "退货期限", "question": "退货期限是多少？", "semantic_search": "true"},
        )).json()
        check(
            "中文语义退货",
            cjk.get("citations") == [2] and "七" in cjk.get("answer", ""),
            f"citations={cjk.get('citations')} answer={cjk.get('answer')}",
        )

        missing = (await client.post(
            f"/library/{chinese['document_id']}/query",
            data={"question": "客服电话是多少？", "semantic_search": "true"},
        )).json()
        check(
            "无依据问题",
            missing.get("matches") == [] and missing.get("citations") == [],
            f"matches={missing.get('matches')} citations={missing.get('citations')}",
        )

        compact_response = await client.post(
            f"/library/{english['document_id']}/query",
            data={
                "question": "How many days do customers have to request a refund?",
                "semantic_search": "true",
                "compact_response": "true",
            },
        )
        compact = compact_response.json()
        check(
            "精简响应",
            "chunks" not in compact
            and all(page["page"] in compact.get("citations", []) for page in compact.get("pages", [])),
            f"{len(compact_response.content)} 字节",
        )

        removed = await client.delete(f"/library/{english['document_id']}")
        after = (await client.get("/library")).json()["documents"]
        check("删除后剩一份", removed.status_code == 204 and len(after) == 1, f"{len(after)} 份")

        gone = await client.post(f"/library/{english['document_id']}/query", data={"question": "退款"})
        check("旧 ID 返回 404", gone.status_code == 404)


def main():
    parser = argparse.ArgumentParser(description="冷启动演示复测。")
    parser.add_argument("--port", type=int, default=0, help="临时服务端口，默认 0 表示由系统分配空闲端口")
    args = parser.parse_args()

    os.environ["SMARTDOCS_LLM_URL"] = "http://127.0.0.1:11434/v1/chat/completions"
    os.environ.setdefault("SMARTDOCS_LLM_MODEL", "qwen2.5:1.5b")
    os.environ.setdefault("SMARTDOCS_LLM_API_KEY", "")

    temp_root = ROOT / "workspace_files" / "tmp"
    temp_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=temp_root) as folder:
        os.environ["SMARTDOCS_DATABASE_PATH"] = str(Path(folder) / "demo.sqlite3")

        from main import app

        server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=args.port, log_level="warning")
        )

        async def runner():
            task = asyncio.create_task(server.serve())

            async def wait_started():
                while not server.started:
                    await asyncio.sleep(0.1)

            try:
                await asyncio.wait_for(wait_started(), timeout=30)
            except asyncio.TimeoutError:
                server.should_exit = True
                await task
                raise SystemExit("临时服务 30 秒内没有启动，已中止。") from None

            # 端口传 0 时由系统分配，这里读出实际使用的端口。
            port = server.servers[0].sockets[0].getsockname()[1]
            base = f"http://127.0.0.1:{port}"
            print(f"冷启动服务：{base}")
            try:
                await run_checks(base)
            finally:
                server.should_exit = True
                await task

        asyncio.run(runner())

    failed = [name for name, ok in results if not ok]
    print(f"\n结果：{len(results) - len(failed)}/{len(results)} 通过")
    if failed:
        print("失败项目：" + "、".join(failed))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
