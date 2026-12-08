import asyncio
import json
import os
import re
import sys
import unittest
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
import pymupdf
from fastapi import HTTPException
from httpx import ASGITransport, AsyncClient

import document_store
from evaluate_document_qa import CASES, response_body, select_cases
from main import (
    app,
    create_pdf_executor,
    drop_citations_without_answer_numbers,
    read_pdf_bytes,
    shares_content,
    text_numbers,
)
from pdf_text import extract_pages
from run_demo import ollama_status


def app_client():
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver")


def test_temp_root():
    # 默认仍用项目内目录；环境受限时可用 SMARTDOCS_TEST_TMP 指向可写位置。
    root = Path(
        os.getenv("SMARTDOCS_TEST_TMP")
        or Path(__file__).resolve().parent / "workspace_files" / "tmp"
    )
    root.mkdir(parents=True, exist_ok=True)
    return root


class _StubUpload:
    """只实现 read_pdf_bytes 用到的 filename 和 read，避免构造真实上传。"""

    def __init__(self, filename, content):
        self.filename = filename
        self._content = content

    async def read(self, size=-1):
        return self._content if size is None or size < 0 else self._content[:size]


class DocumentQuestionAnsweringTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((30, 30), "Shipping takes 3 business days.")
            pdf.new_page().insert_text(
                (30, 30), "Refunds are available within 14 days of purchase.\nRefund\npolicy"
            )
            cls.pdf_bytes = pdf.tobytes()

    async def asyncSetUp(self):
        # 本机 HTTP 客户端初始化可能超过默认的 0.1 秒调试告警阈值。
        asyncio.get_running_loop().slow_callback_duration = 1.0

    async def test_upload_size_boundary(self):
        # read(max_size + 1) 是为了区分「恰好 10 MiB」和「超出 1 字节」。
        max_size = 10 * 1024 * 1024
        header = b"%PDF-1.7\n"
        exact = header + b"0" * (max_size - len(header))
        over = header + b"0" * (max_size - len(header) + 1)

        filename, content = await read_pdf_bytes(_StubUpload("OK.PDF", exact))
        self.assertEqual(filename, "OK.PDF")
        self.assertEqual(len(content), max_size)

        with self.assertRaises(HTTPException) as too_large:
            await read_pdf_bytes(_StubUpload("big.pdf", over))
        self.assertEqual(too_large.exception.status_code, 413)

        with self.assertRaises(HTTPException) as wrong_type:
            await read_pdf_bytes(_StubUpload("notes.txt", exact))
        self.assertEqual(wrong_type.exception.status_code, 400)

    async def test_demo_launcher_reports_ollama_readiness(self):
        request = httpx.Request("GET", "http://127.0.0.1:11434/api/tags")
        required = ("chat-test", "embed-test")
        for body, expected in [
            ({"models": [{"name": name} for name in required]}, "均已安装"),
            ({"models": [{"name": "chat-test"}]}, "缺少模型：embed-test"),
            ({"models": None}, "无法读取"),
        ]:
            with self.subTest(body=body), patch(
                "run_demo.httpx.get", return_value=httpx.Response(200, json=body, request=request)
            ):
                self.assertIn(expected, ollama_status(required))
        with patch("run_demo.httpx.get", side_effect=httpx.ConnectError("offline", request=request)):
            self.assertIn("未能访问本机 Ollama", ollama_status(required))

    async def test_pdf_worker_preserves_pdf_validation_and_page_numbers(self):
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((30, 30), "Sample text")
            encrypted = pdf.tobytes(
                encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="reader"
            )

        async with app.router.lifespan_context(app), app_client() as client:
            invalid = await client.post(
                "/documents", files={"file": ("broken.pdf", b"%PDF-1.7\ninvalid")}
            )
            self.assertEqual(invalid.status_code, 400, invalid.text)
            self.assertIn("无法读取 PDF", invalid.json()["detail"])
            protected = await client.post("/documents", files={"file": ("protected.pdf", encrypted)})
            self.assertEqual(protected.status_code, 400, protected.text)
            self.assertIn("无需密码", protected.json()["detail"])
            valid = await client.post(
                "/documents", files={"file": ("demo.pdf", self.pdf_bytes)}, data={"query": "Refunds"}
            )
            self.assertEqual(valid.status_code, 200, valid.text)
            self.assertEqual(valid.json()["matches"][0]["page"], 2)

    async def test_pdf_worker_is_replaced_after_concurrent_failures(self):
        pending = []

        def broken_submit(*args):
            future = Future()
            pending.append(future)
            if len(pending) == 2:
                for request in pending:
                    request.set_exception(BrokenProcessPool("simulated worker failure"))
            return future

        files = {"file": ("demo.pdf", self.pdf_bytes)}
        with patch("main.create_pdf_executor", wraps=create_pdf_executor) as create:
            async with app.router.lifespan_context(app), app_client() as client:
                failed_executor = app.state.pdf_executor
                with patch.object(failed_executor, "submit", side_effect=broken_submit):
                    failed = await asyncio.wait_for(asyncio.gather(
                        client.post("/documents", files=files),
                        client.post("/documents", files=files),
                    ), timeout=5)
                self.assertEqual([response.status_code for response in failed], [503, 503])
                replacement = app.state.pdf_executor
                self.assertIsNot(replacement, failed_executor)
                self.assertEqual(create.call_count, 2)
                valid = await client.post("/documents", files=files, data={"query": "Refunds"})
                self.assertEqual(valid.status_code, 200, valid.text)
                self.assertEqual(valid.json()["matches"][0]["page"], 2)
        self.assertFalse(hasattr(app.state, "pdf_executor"))
        with self.assertRaises(RuntimeError):
            replacement.submit(len, "")

    async def test_model_requests_reuse_clients_until_shutdown(self):
        created = []
        requests = []

        def local_client(**kwargs):
            client_index = len(created)

            def upstream(request):
                authorization = request.headers.get("Authorization")
                requests.append((client_index, request.url.path, request.extensions["timeout"]["read"], authorization))
                if request.url.path == "/api/embed":
                    inputs = json.loads(request.content)["input"]
                    return httpx.Response(200, json={"embeddings": [[1.0, 0.0] for _ in inputs]})
                answer = json.dumps({"answer": "14 days", "citations": [2]})
                return httpx.Response(200, json={"choices": [{"message": {"content": answer}}]})

            client = AsyncClient(transport=httpx.MockTransport(upstream), **kwargs)
            created.append(client)
            return client

        with patch("main.httpx.AsyncClient", side_effect=local_client), patch.dict(
            os.environ,
            {
                "SMARTDOCS_LLM_URL": "http://127.0.0.1:11434/v1/chat/completions",
                "SMARTDOCS_LLM_MODEL": "qwen2.5:1.5b",
                "SMARTDOCS_LLM_API_KEY": "test-token",
            },
        ):
            async with app.router.lifespan_context(app), app_client() as client:
                for query in ("Shipping", "Refunds"):
                    response = await client.post(
                        "/documents", files={"file": ("demo.pdf", self.pdf_bytes)},
                        data={"query": query, "question": "What is the refund window?",
                              "semantic_search": "true"},
                    )
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(response.json()["citations"], [2])
                self.assertEqual(len(created), 2)
                self.assertTrue(all(not client.is_closed for client in created))
            self.assertTrue(all(client.is_closed for client in created))
        self.assertEqual(requests, [
            (0, "/api/embed", 60, None),
            (1, "/v1/chat/completions", 30, "Bearer test-token"),
        ] * 2)

    async def test_model_request_uses_json_schema_limited_to_retrieved_pages(self):
        bodies = []

        def upstream(request):
            bodies.append(json.loads(request.content))
            content = json.dumps({"answer": "14 days", "citations": [2]})
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

        real_client = httpx.AsyncClient

        def local_client(**kwargs):
            return real_client(transport=httpx.MockTransport(upstream), **kwargs)

        with patch("main.httpx.AsyncClient", side_effect=local_client), patch.dict(
            os.environ,
            {
                "SMARTDOCS_LLM_URL": "http://127.0.0.1:11434/v1/chat/completions",
                "SMARTDOCS_LLM_MODEL": "qwen2.5:1.5b",
                "SMARTDOCS_LLM_API_KEY": "",
            },
        ):
            async with app_client() as client:
                response = await client.post(
                    "/documents",
                    files={"file": ("demo.pdf", self.pdf_bytes)},
                    data={"query": "Refunds", "question": "What is the refund window?"},
                )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(bodies), 1)
        body = bodies[0]
        self.assertEqual(body["temperature"], 0)
        response_format = body["response_format"]
        self.assertEqual(response_format["type"], "json_schema")
        self.assertTrue(response_format["json_schema"]["strict"])
        schema = response_format["json_schema"]["schema"]
        self.assertEqual(schema["required"], ["answer", "citations"])
        self.assertFalse(schema["additionalProperties"])
        # 关键词只命中第 2 页，允许的引用页码应正好是这一页。
        self.assertEqual(schema["properties"]["citations"]["items"], {"type": "integer", "enum": [2]})
        payload = json.loads(body["messages"][1]["content"])
        self.assertEqual([source["page"] for source in payload["sources"]], [2])

    async def test_citation_outside_retrieved_pages_is_rejected(self):
        real_client = httpx.AsyncClient
        # 页码越界、页码类型错误、混入越界页都必须由应用侧校验拦下。
        for citations in ([3], ["2"], [2, 3]):
            with self.subTest(citations=citations):
                def upstream(request, reply_citations=citations):
                    content = json.dumps({"answer": "14 days", "citations": reply_citations})
                    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

                def local_client(**kwargs):
                    return real_client(transport=httpx.MockTransport(upstream), **kwargs)

                with patch("main.httpx.AsyncClient", side_effect=local_client), patch.dict(
                    os.environ,
                    {
                        "SMARTDOCS_LLM_URL": "http://127.0.0.1:11434/v1/chat/completions",
                        "SMARTDOCS_LLM_MODEL": "qwen2.5:1.5b",
                        "SMARTDOCS_LLM_API_KEY": "",
                    },
                ):
                    async with app_client() as client:
                        response = await client.post(
                            "/documents",
                            files={"file": ("demo.pdf", self.pdf_bytes)},
                            data={"query": "Refunds", "question": "What is the refund window?"},
                        )

                self.assertEqual(response.status_code, 502, response.text)
                self.assertIn("模型回答或引用页码无效", response.json()["detail"])

    def test_citation_number_guard_keeps_supported_pages(self):
        sources = [
            {"page": 1, "text": "Shipping takes 3 business days."},
            {"page": 2, "text": "Refunds are available within 14 days of purchase."},
            {"page": 3, "text": "更换电池免费。"},
        ]
        cases = [
            ("3 business days", [1, 2], [1]),
            ("14 days", [1, 2], [2]),
            # 页码说明不是内容数字，剥掉后仍按正文数字判断。
            ("第 2 页：3 business days", [1, 2], [1]),
            # 页面里没有数字时无法判断，保留该页。
            ("免费", [3], [3]),
            # 所有引用页都对不上时不删，避免把有效引用全清空。
            ("50 元", [1, 2], [1, 2]),
        ]
        for answer, citations, expected in cases:
            with self.subTest(answer=answer, citations=citations):
                self.assertEqual(
                    drop_citations_without_answer_numbers(answer, citations, sources), expected
                )

    def test_chinese_numbers_participate_in_citation_check(self):
        # 「七天内」和「7 天」要转换成同一个数字，才能比较引用页。
        self.assertEqual(text_numbers("七天内"), text_numbers("7 天"))
        self.assertIn("29", text_numbers("二十九元"))
        self.assertIn("59", text_numbers("五十九元"))
        self.assertIn("300", text_numbers("三百元"))
        self.assertEqual(text_numbers("两周内"), {"14"})
        self.assertIn("14", text_numbers("fourteen days"))
        self.assertIn("7", text_numbers("within one week"))
        # 「第三周」是序号，不是三周，不能换算成 21。
        self.assertNotIn("21", text_numbers("第三周"))

        sources = [
            {"page": 1, "text": "商品可在签收后七天内寄回。"},
            {"page": 2, "text": "退款将在收到商品后五个工作日内处理。"},
            {"page": 3, "text": "如需退货，请联系客服获取地址。"},
        ]
        # 第 2 页写了别的天数，第 3 页没有数字也没有共同词，都不是这条回答的依据。
        self.assertEqual(
            drop_citations_without_answer_numbers("七天内", [1, 2, 3], sources), [1]
        )
        # 中文数字回答和阿拉伯数字原文也要能对上。
        self.assertEqual(
            drop_citations_without_answer_numbers(
                "十四天内可以退款", [1], [{"page": 1, "text": "within 14 days of purchase"}]
            ),
            [1],
        )

    def test_number_recognition_edge_cases(self):
        # 月份不换算：「半个月」在不同文档里可能是 14 天，也可能按 15 天算。
        self.assertNotIn("15", text_numbers("半个月内"))
        # 作代词用的 one 后面没有时间单位，不当成数字。
        self.assertNotIn("1", text_numbers("one of the sources"))
        # 没有数字的回答不触发任何删减。
        sources = [{"page": 1, "text": "全年保修。"}, {"page": 2, "text": "以订单页面为准。"}]
        self.assertEqual(drop_citations_without_answer_numbers("暂时无法确定", [1, 2], sources), [1, 2])
        # 中文只重合一个字不算相关，避免把目录页当成依据。
        self.assertTrue(shares_content("专业版59元", "专业版每月59元。"))
        self.assertFalse(shares_content("专业版59元", "会员价格表：下表列出各版本月费。"))

    def test_check_runner_stops_hung_subprocess(self):
        # 自检脚本调用子进程时必须带超时，否则测试或演示卡住会让整轮无限挂起。
        from check import run_subprocess

        ok = run_subprocess(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            timeout=1,
            label="测试子进程",
        )
        self.assertFalse(ok)

    def test_evaluation_helpers_handle_bad_responses(self):
        self.assertEqual(len(select_cases(None)), len(CASES))
        self.assertEqual([case[0] for case in select_cases(["screen_price"])], ["screen_price"])
        self.assertEqual(select_cases(["missing"]), [])

        # 上游返回 HTML 时不能让评估脚本抛异常，应记成可读的失败原因。
        html_error = httpx.Response(502, content=b"<html>bad gateway</html>")
        self.assertIn("非 JSON 响应", response_body(html_error)["detail"])
        self.assertEqual(response_body(httpx.Response(200, json={"answer": "3 days"})), {"answer": "3 days"})

    def test_two_column_content_keeps_column_order(self):
        # 双栏 PDF 的内容流通常是逐栏写入的，提取后应保持整栏连续；
        # 一旦改成按坐标排序，左右栏会逐行交错，跨行词组就被拆开。
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            for index, text in enumerate(("退货政策说明", "商品可在签收后七天")):
                page.insert_text((30, 60 + index * 18), text, fontname="china-s")
            for index, text in enumerate(("发票说明", "不提供纸质发票")):
                page.insert_text((320, 60 + index * 18), text, fontname="china-s")
            extracted = extract_pages(pdf.tobytes())[0]["text"]

        self.assertLess(extracted.index("商品可在签收后七天"), extracted.index("发票说明"))

    async def test_form_field_names_match_the_workbench(self):
        # 工作台按这些字段名提交表单，改名会让提问或上传静默失败。
        async with app_client() as client:
            schema = (await client.get("/openapi.json")).json()

        def form_definition(path):
            content = schema["paths"][path]["post"]["requestBody"]["content"]
            body = next(iter(content.values()))["schema"]
            return schema["components"]["schemas"][body["$ref"].split("/")[-1]]

        upload = form_definition("/documents")
        self.assertEqual(
            set(upload["properties"]),
            {"file", "query", "vector_search", "question", "semantic_search"},
        )
        self.assertEqual(upload["required"], ["file"])

        query = form_definition("/library/{document_id}/query")
        self.assertEqual(
            set(query["properties"]),
            {"query", "vector_search", "question", "semantic_search", "compact_response"},
        )

        wide = form_definition("/library/query")
        self.assertEqual(
            set(wide["properties"]),
            {"query", "vector_search", "question", "semantic_search"},
        )

        # 工作台实际提交的字段必须都存在于接口定义里。
        script = (Path(__file__).resolve().parent / "web" / "workspace.js").read_text(encoding="utf-8")
        sent = set(re.findall(r'data\.set\("([a-z_]+)"', script))
        self.assertTrue(sent, "没有从 workspace.js 解析到提交字段")
        self.assertLessEqual(sent, set(upload["properties"]) | set(query["properties"]))

    def test_workbench_element_ids_and_assets_exist(self):
        # 工作台用 byId 取元素，id 写错会让对应功能静默失效（拿到 null），
        # 这类错误在后端测试和人工点选里都不容易发现。
        root = Path(__file__).resolve().parent
        html = (root / "web" / "index.html").read_text(encoding="utf-8")
        script = (root / "web" / "workspace.js").read_text(encoding="utf-8")

        used = set(re.findall(r'byId\("([^"]+)"\)', script))
        defined = set(re.findall(r'id="([^"]+)"', html))
        self.assertTrue(used, "没有从 workspace.js 解析到 byId 调用")
        self.assertEqual(sorted(used - defined), [], "这些 id 在 index.html 里不存在")

        for asset in re.findall(r'(?:href|src)="(/assets/[^"]+)"', html):
            path = root / "web" / asset.removeprefix("/assets/")
            self.assertTrue(path.is_file(), f"index.html 引用了不存在的资源 {asset}")

    async def test_citation_with_another_number_is_dropped(self):
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((30, 30), "Shipping takes 3 business days.")
            pdf.new_page().insert_text(
                (30, 30), "Refunds are available within 14 days of purchase."
            )
            content = pdf.tobytes()

        def upstream(request):
            reply = json.dumps({"answer": "3 business days", "citations": [1, 2]})
            return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})

        real_client = httpx.AsyncClient

        def local_client(**kwargs):
            return real_client(transport=httpx.MockTransport(upstream), **kwargs)

        with patch("main.httpx.AsyncClient", side_effect=local_client), patch.dict(
            os.environ,
            {
                "SMARTDOCS_LLM_URL": "http://127.0.0.1:11434/v1/chat/completions",
                "SMARTDOCS_LLM_MODEL": "qwen2.5:1.5b",
                "SMARTDOCS_LLM_API_KEY": "",
            },
        ):
            async with app_client() as client:
                response = await client.post(
                    "/documents",
                    files={"file": ("demo.pdf", content)},
                    data={"query": "days", "question": "How many business days does shipping take?"},
                )

        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        # 检索结果不变，只去掉没有回答数字的那一页引用。
        self.assertEqual([match["page"] for match in body["matches"]], [1, 2])
        self.assertEqual(body["citations"], [1])
        self.assertEqual(body["answer"], "3 business days")

    async def test_model_failures_have_actionable_messages(self):
        real_client = httpx.AsyncClient
        remote_detail = "private upstream detail"
        cases = [
            (True, httpx.ConnectError(remote_detail), 503, "无法连接语义检索服务"),
            (False, httpx.ReadTimeout(remote_detail), 504, "问答服务响应超时"),
            (True, httpx.Response(404, json={"error": f"model '{remote_detail}' not found"}), 503, "语义检索模型未找到"),
            (False, httpx.Response(404, json={"error": {"code": "model_not_found", "message": remote_detail}}), 503, "问答模型未找到"),
            (False, httpx.Response(404, json={"error": {"code": None, "message": f"model '{remote_detail}' not found"}}), 503, "问答模型未找到"),
            (False, httpx.Response(404, text=remote_detail), 502, "问答接口不存在"),
            (False, httpx.Response(401, text=remote_detail), 502, "问答服务鉴权失败"),
            (True, httpx.Response(200, json={"embeddings": []}), 502, "向量格式无效"),
            (False, httpx.Response(200, json={"choices": []}), 502, "内容格式无效"),
        ]
        for semantic_search, failure, expected_status, expected_detail in cases:
            with self.subTest(detail=expected_detail):
                def upstream(request):
                    if isinstance(failure, Exception):
                        raise failure
                    return failure

                def local_client(**kwargs):
                    return real_client(transport=httpx.MockTransport(upstream), **kwargs)

                with patch("main.httpx.AsyncClient", side_effect=local_client), patch.dict(
                    os.environ, {"SMARTDOCS_LLM_URL": "http://127.0.0.1:11434/v1/chat/completions",
                                 "SMARTDOCS_LLM_MODEL": "qwen2.5:1.5b", "SMARTDOCS_LLM_API_KEY": ""}
                ):
                    async with app_client() as client:
                        response = await client.post(
                            "/documents", files={"file": ("demo.pdf", self.pdf_bytes)},
                            data={"query": "Refunds", "question": "What is the refund window?",
                                  "semantic_search": str(semantic_search).lower()},
                        )
                self.assertEqual(response.status_code, expected_status, response.text)
                self.assertIn(expected_detail, response.json()["detail"])
                self.assertNotIn(remote_detail, response.text)

    async def test_library_saves_pages_for_later_query(self):
        temp_root = test_temp_root()
        with TemporaryDirectory(dir=temp_root) as folder, patch.dict(
            os.environ, {"SMARTDOCS_DATABASE_PATH": str(Path(folder) / "library.sqlite3")}
        ):
            async with app_client() as client:
                files = {"file": ("test.pdf", self.pdf_bytes, "application/pdf")}
                response = await client.post("/library", files=files)
                self.assertEqual(response.status_code, 201, response.text)
                saved = response.json()
                invalid = await client.post("/library", files={"file": ("invalid.pdf", b"bad")})
                self.assertEqual(invalid.status_code, 400)

            async with app_client() as client:
                self.assertEqual((await client.get("/library")).json(), {"documents": [saved]})
                document_id = saved["document_id"]
                result = await client.post(f"/library/{document_id}/query", data={"query": "Refunds"})
                self.assertEqual(result.status_code, 200, result.text)
                self.assertEqual(result.json()["document_id"], document_id)
                self.assertEqual(result.json()["filename"], "test.pdf")
                self.assertEqual(result.json()["size_bytes"], len(self.pdf_bytes))
                self.assertEqual(result.json()["matches"][0]["page"], 2)
                self.assertEqual((await client.post(f"/library/{document_id + 1}/query")).status_code, 404)

                route = f"/library/{document_id}/query"
                fields = {"query": "Refunds", "question": "What is the refund window?"}
                with patch("main.generate_answer", return_value=("14 days", [2])):
                    full = (await client.post(route, data=fields)).json()
                    compact = (await client.post(route, data={**fields, "compact_response": "true"})).json()
                self.assertEqual(len(full["pages"]), 2)
                self.assertIn("chunks", full)
                self.assertNotIn("chunks", compact)
                self.assertEqual(compact["pages"], [full["pages"][1]])
                for field in ("document_id", "matches", "answer", "citations"):
                    self.assertEqual(compact[field], full[field])

    async def test_library_wide_query_returns_sources_from_every_document(self):
        # 两份文档必须来自独立的 PDF 对象，否则第二个文件会包含前面所有页。
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((30, 30), "Refund policy applies to all orders.")
            refund_pdf = pdf.tobytes()
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((30, 30), "Refund requests need an order number.")
            returns_pdf = pdf.tobytes()

        with TemporaryDirectory(dir=test_temp_root()) as folder, patch.dict(
            os.environ, {"SMARTDOCS_DATABASE_PATH": str(Path(folder) / "library.sqlite3")}
        ):
            async with app_client() as client:
                first = await client.post("/library", files={"file": ("refund.pdf", refund_pdf)})
                second = await client.post("/library", files={"file": ("returns.pdf", returns_pdf)})
                self.assertEqual(first.status_code, 201, first.text)
                self.assertEqual(second.status_code, 201, second.text)

                response = await client.post("/library/query", data={"query": "Refund"})
                self.assertEqual(response.status_code, 200, response.text)
                body = response.json()
                self.assertEqual(body["document_count"], 2)
                self.assertEqual(
                    {match["filename"] for match in body["matches"]},
                    {"refund.pdf", "returns.pdf"},
                )
                self.assertEqual(len(body["matches"]), 2)
                self.assertEqual(
                    {match["citation_key"] for match in body["matches"]},
                    {
                        f"d{first.json()['document_id']}p1",
                        f"d{second.json()['document_id']}p1",
                    },
                )
                # 只检索、不提问时不调用模型，也不产生引用。
                self.assertEqual(body["citations"], [])
                self.assertEqual(body["pages"], [])
                self.assertIn("页原文", body["answer"])

    async def test_library_wide_answer_maps_source_ids_to_documents(self):
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((30, 30), "Refunds are available within 14 days.")
            pdf_bytes = pdf.tobytes()
        bodies = []
        with TemporaryDirectory(dir=test_temp_root()) as folder, patch.dict(
            os.environ, {"SMARTDOCS_DATABASE_PATH": str(Path(folder) / "library.sqlite3")}
        ):
            async with app_client() as client:
                saved = await client.post("/library", files={"file": ("refund.pdf", pdf_bytes)})
                self.assertEqual(saved.status_code, 201, saved.text)
                saved = saved.json()
                key = f"d{saved['document_id']}p1"

                def upstream(request):
                    bodies.append(json.loads(request.content))
                    content = json.dumps({"answer": "14 天", "citations": [key]})
                    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

                real_client = httpx.AsyncClient

                def local_client(**kwargs):
                    return real_client(transport=httpx.MockTransport(upstream), **kwargs)

                with patch("main.httpx.AsyncClient", side_effect=local_client), patch.dict(
                    os.environ,
                    {
                        "SMARTDOCS_LLM_URL": "http://127.0.0.1:11434/v1/chat/completions",
                        "SMARTDOCS_LLM_MODEL": "qwen2.5:1.5b",
                        "SMARTDOCS_LLM_API_KEY": "",
                    },
                ):
                    response = await client.post(
                        "/library/query",
                        data={"query": "Refund", "question": "退款期限是多久？"},
                    )

                self.assertEqual(response.status_code, 200, response.text)
                body = response.json()
                self.assertEqual(body["answer"], "14 天")
                self.assertEqual(
                    body["citations"],
                    [{"document_id": saved["document_id"], "filename": "refund.pdf", "page": 1}],
                )
                self.assertEqual(body["pages"][0]["filename"], "refund.pdf")
                self.assertIn("14 days", body["pages"][0]["text"])

        self.assertEqual(len(bodies), 1)
        items = bodies[0]["response_format"]["json_schema"]["schema"]["properties"]["citations"]["items"]
        # 全库问答的引用键是「d文档IDp页码」，模型只能从本次来源里选。
        self.assertEqual(items, {"type": "string", "enum": [key]})
        payload = json.loads(bodies[0]["messages"][1]["content"])
        self.assertEqual(
            payload["sources"],
            [{"page": key, "text": "Refunds are available within 14 days."}],
        )

    async def test_library_wide_query_requires_documents(self):
        with TemporaryDirectory(dir=test_temp_root()) as folder, patch.dict(
            os.environ, {"SMARTDOCS_DATABASE_PATH": str(Path(folder) / "library.sqlite3")}
        ):
            async with app_client() as client:
                response = await client.post("/library/query", data={"query": "Refund"})
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("文档库为空", response.json()["detail"])

    async def test_library_reuses_identical_uploads_without_reparsing(self):
        temp_root = test_temp_root()
        files = {"file": ("demo.pdf", self.pdf_bytes)}
        with TemporaryDirectory(dir=temp_root) as folder, patch.dict(
            os.environ, {"SMARTDOCS_DATABASE_PATH": str(Path(folder) / "library.sqlite3")}
        ):
            async with app_client() as client:
                duplicates = await asyncio.gather(
                    client.post("/library", files=files),
                    client.post("/library", files=files),
                )
                self.assertEqual(sorted(response.status_code for response in duplicates), [200, 201])
                saved, duplicate = (response.json() for response in duplicates)
                self.assertEqual(saved, duplicate)
                self.assertEqual((await client.get("/library")).json(), {"documents": [saved]})

                with patch("main.extract_pages", side_effect=AssertionError("duplicate was parsed")):
                    again = await client.post("/library", files=files)
                self.assertEqual(again.status_code, 200, again.text)
                self.assertEqual(again.json(), saved)

                with pymupdf.open() as pdf:
                    pdf.new_page().insert_text((30, 30), "Updated purchase terms.")
                    changed = await client.post("/library", files={"file": ("demo.pdf", pdf.tobytes())})
                self.assertEqual(changed.status_code, 201, changed.text)
                renamed = await client.post("/library", files={"file": ("renamed.pdf", self.pdf_bytes)})
                self.assertEqual(renamed.status_code, 201, renamed.text)
                self.assertEqual(len((await client.get("/library")).json()["documents"]), 3)

                deleted = await client.delete(f"/library/{saved['document_id']}")
                self.assertEqual(deleted.status_code, 204, deleted.text)
                restored = await client.post("/library", files=files)
                self.assertEqual(restored.status_code, 201, restored.text)
                self.assertGreater(restored.json()["document_id"], saved["document_id"])

    async def test_image_only_pdf_is_rejected_but_blank_pages_are_kept(self):
        temp_root = test_temp_root()
        with pymupdf.open() as pdf:
            image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 12, 12), False)
            image.clear_with(180)
            pdf.new_page().insert_image((30, 30, 120, 120), pixmap=image)
            scan = pdf.tobytes()
            pdf.new_page().insert_text((30, 30), "Refunds are available within 14 days.")
            mixed = pdf.tobytes()

        with TemporaryDirectory(dir=temp_root) as folder, patch.dict(
            os.environ, {"SMARTDOCS_DATABASE_PATH": str(Path(folder) / "library.sqlite3")}
        ):
            async with app_client() as client:
                for route in ("/documents", "/library"):
                    with self.subTest(route=route):
                        response = await client.post(route, files={"file": ("scan.pdf", scan)})
                        self.assertEqual(response.status_code, 422, response.text)
                        self.assertIn("未从 PDF 提取到文本", response.json()["detail"])
                self.assertEqual((await client.get("/library")).json(), {"documents": []})

                saved = await client.post("/library", files={"file": ("mixed.pdf", mixed)})
                self.assertEqual(saved.status_code, 201, saved.text)
                result = await client.post(
                    f"/library/{saved.json()['document_id']}/query", data={"query": "Refunds"}
                )
                self.assertEqual(result.status_code, 200, result.text)
                body = result.json()
                self.assertEqual(body["pages"][0], {"page": 1, "text": ""})
                self.assertEqual(body["matches"][0]["page"], 2)

    async def test_library_reuses_embeddings_and_refreshes_changed_model(self):
        digest = "version-one"
        metadata_failure = None
        input_counts = []

        def ollama(request):
            if request.url.path == "/api/tags":
                if metadata_failure is not None:
                    return metadata_failure
                return httpx.Response(200, json={
                    "models": [{"name": "qwen3-embedding:0.6b", "digest": digest}],
                })
            inputs = json.loads(request.content)["input"]
            input_counts.append(len(inputs))
            return httpx.Response(200, json={"embeddings": [[1.0, 0.0] for _ in inputs]})

        real_client = httpx.AsyncClient

        def local_client(**kwargs):
            return real_client(transport=httpx.MockTransport(ollama), **kwargs)

        temp_root = test_temp_root()
        with TemporaryDirectory(dir=temp_root) as folder, patch.dict(
            os.environ, {"SMARTDOCS_DATABASE_PATH": str(Path(folder) / "embeddings.sqlite3")}
        ), patch("main.httpx.AsyncClient", side_effect=local_client):
            async with app_client() as client:
                saved = await client.post("/library", files={"file": ("demo.pdf", self.pdf_bytes)})
                self.assertEqual(saved.status_code, 201, saved.text)
                route = f"/library/{saved.json()['document_id']}/query"
                cold = await client.post(route, data={"query": "refund", "semantic_search": "true"})
                self.assertEqual(cold.status_code, 200, cold.text)

            async with app_client() as client:
                warm = await client.post(route, data={"query": "shipping", "semantic_search": "true"})
                self.assertEqual(warm.status_code, 200, warm.text)
                self.assertEqual(cold.json()["matches"], warm.json()["matches"])

                for metadata_failure in (
                    httpx.Response(503),
                    httpx.Response(200, json={"models": None}),
                ):
                    fallback = await client.post(
                        route, data={"query": "refund", "semantic_search": "true"}
                    )
                    self.assertEqual(fallback.status_code, 200, fallback.text)
                    self.assertEqual(cold.json()["matches"], fallback.json()["matches"])

                metadata_failure = None
                reused = await client.post(route, data={"query": "refund", "semantic_search": "true"})
                self.assertEqual(reused.status_code, 200, reused.text)
                digest = "version-two"
                refreshed = await client.post(route, data={"query": "refund", "semantic_search": "true"})
                self.assertEqual(refreshed.status_code, 200, refreshed.text)

                for corrupt in ("not JSON", "[[\"bad\",0],[1,0]]", "[[1],[1]]"):
                    with closing(document_store.connect()) as database, database:
                        database.execute("UPDATE document_embeddings SET vectors_json = ?", (corrupt,))
                    repaired = await client.post(route, data={"query": "refund", "semantic_search": "true"})
                    self.assertEqual(repaired.status_code, 200, repaired.text)
                    self.assertEqual(refreshed.json()["matches"], repaired.json()["matches"])

                warm_again = await client.post(route, data={"query": "refund", "semantic_search": "true"})
                self.assertEqual(warm_again.status_code, 200, warm_again.text)

        self.assertEqual(input_counts, [3, 1, 3, 3, 1, 3, 3, 3, 1, 3, 1])

    async def test_library_delete_cleans_cache_without_reusing_old_id(self):
        temp_root = test_temp_root()
        with TemporaryDirectory(dir=temp_root) as folder, patch.dict(
            os.environ, {"SMARTDOCS_DATABASE_PATH": str(Path(folder) / "library.sqlite3")}
        ):
            async with app_client() as client:
                # 模拟旧版本数据库中已存在、尚未初始化 ID 序列的文档。
                with closing(document_store.connect()) as database, database:
                    document_store.ensure_schema(database)
                    database.executemany(
                        "INSERT INTO documents (document_id, filename, size_bytes, pages_json) VALUES (?, ?, 1, '[]')",
                        [(2, "keep.pdf"), (7, "delete.pdf")],
                    )
                document_store.save_embeddings(7, "old-key", [[1.0, 0.0]])
                self.assertIsNotNone(document_store.load_embeddings(7, "old-key"))

                response = await client.delete("/library/7")
                self.assertEqual(response.status_code, 204, response.text)
                self.assertEqual(response.content, b"")
                self.assertEqual((await client.delete("/library/7")).status_code, 404)
                self.assertEqual((await client.post("/library/7/query")).status_code, 404)
                self.assertEqual((await client.get("/library")).json()["documents"][0]["document_id"], 2)
                self.assertIsNone(document_store.load_embeddings(7, "old-key"))

                # 模拟删除前开始的查询在删除后才尝试写入缓存。
                document_store.save_embeddings(7, "old-key", [[1.0, 0.0]])
                self.assertIsNone(document_store.load_embeddings(7, "old-key"))
                saved = await client.post("/library", files={"file": ("new.pdf", self.pdf_bytes)})
                self.assertEqual(saved.status_code, 201, saved.text)
                self.assertEqual(saved.json()["document_id"], 8)

    async def ask(self, query, question, pdf_bytes=None, *, vector_search=False, semantic_search=False):
        if pdf_bytes is None:
            pdf_bytes = self.pdf_bytes
        with patch.dict(
            os.environ,
            {
                "SMARTDOCS_LLM_URL": "http://127.0.0.1:11434/v1/chat/completions",
                "SMARTDOCS_LLM_MODEL": os.getenv("SMARTDOCS_TEST_LLM_MODEL", "qwen2.5:1.5b"),
                "SMARTDOCS_LLM_API_KEY": "",
            },
        ):
            async with app_client() as client:
                response = await client.post(
                    "/documents",
                    files={"file": ("test.pdf", pdf_bytes, "application/pdf")},
                    data={
                        "query": query,
                        "question": question,
                        "vector_search": str(vector_search).lower(),
                        "semantic_search": str(semantic_search).lower(),
                    },
                )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    async def test_answers_cite_the_correct_page(self):
        cases = [
            ("Shipping", "How many business days does shipping take?", "3", 1),
            ("Refunds", "How many days do customers have to request a refund?", "14", 2),
        ]
        for query, question, expected_number, page in cases:
            with self.subTest(page=page):
                result = await self.ask(query, question)
                self.assertEqual([match["page"] for match in result["matches"]], [page])
                self.assertEqual(result["citations"], [page])
                self.assertRegex(result["answer"], rf"\b{expected_number}\b")

    async def test_no_matching_passage(self):
        result = await self.ask("office", "What is the office address?")
        self.assertEqual(result["matches"], [])
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["answer"], "文档中未检索到可用于回答的片段。")

    async def test_keyword_matches_across_pdf_line_break(self):
        result = await self.ask("refund policy", "")
        self.assertEqual([match["page"] for match in result["matches"]], [2])
        self.assertIn("Refund\npolicy", result["matches"][0]["text"])

    async def test_keyword_matches_across_chunk_boundary(self):
        with pymupdf.open() as pdf:
            pdf.new_page(width=5000).insert_text(
                (30, 30), "A" * 494 + "refund policy"
            )
            result = await self.ask("refund policy", "", pdf.tobytes())
        first, second = result["chunks"]
        self.assertEqual(len(first["text"]), 500)
        self.assertEqual(first["text"][-80:], second["text"][:80])
        self.assertEqual(result["matches"], [{**second, "count": 1}])
        self.assertEqual(second["page"], 1)

    async def test_overlap_does_not_duplicate_a_keyword_result(self):
        base_text = "A" * 450 + "refund policy" + "B" * 80
        for suffix, expected_counts in [("", [1]), ("refund policy", [2, 1])]:
            with self.subTest(expected_counts=expected_counts):
                with pymupdf.open() as pdf:
                    pdf.new_page(width=5000).insert_text((30, 30), base_text + suffix)
                    result = await self.ask("refund policy", "", pdf.tobytes())
                self.assertEqual(
                    [match["count"] for match in result["matches"]], expected_counts
                )

    async def test_vector_search_ignores_overlap_only_results(self):
        base_text = "X" * 450 + "refund policy" + "Y" * 80
        for suffix, expected_count in [("", 1), ("refund policy", 2)]:
            with self.subTest(expected_count=expected_count):
                with pymupdf.open() as pdf:
                    pdf.new_page(width=5000).insert_text((30, 30), base_text + suffix)
                    result = await self.ask("refund policy", "", pdf.tobytes(), vector_search=True)
                self.assertEqual(len(result["chunks"]), 2)
                self.assertEqual(len(result["matches"]), expected_count)
                self.assertTrue(all(match["page"] == 1 for match in result["matches"]))
                self.assertTrue(all(match["score"] > 0 for match in result["matches"]))

    async def test_match_without_enough_evidence(self):
        result = await self.ask("Refunds", "What is the office address?")
        self.assertEqual([match["page"] for match in result["matches"]], [2])
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["answer"], "未能根据检索片段生成带页码的回答。")

    async def test_arrival_question_requires_arrival_evidence(self):
        question = "订单最快什么时候送到？"
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text(
                (30, 30), "常规订单在付款后三个工作日内寄出。", fontname="china-s"
            )
            result = await self.ask("订单", question, pdf.tobytes())
            self.assertEqual([match["page"] for match in result["matches"]], [1])
            self.assertEqual(result["citations"], [])
            self.assertEqual(result["answer"], "未能根据检索片段生成带页码的回答。")

            pdf.new_page().insert_text(
                (30, 30), "常规订单在付款后五个工作日内送达。", fontname="china-s"
            )
            result = await self.ask("送达", question, pdf.tobytes())
            self.assertEqual(result["citations"], [2])
            self.assertRegex(result["answer"], r"五\s*个|5\s*个")

    async def test_price_question_requires_amount_or_free_offer(self):
        for passage, expected_answer in [
            ("更换电池的费用按订单页面处理。", ""),
            ("更换电池的费用为五十元。", r"五十\s*元|50\s*元"),
            ("更换电池免费。", r"免费|不收费|0\s*元"),
        ]:
            with self.subTest(passage=passage):
                with pymupdf.open() as pdf:
                    pdf.new_page().insert_text((30, 30), passage, fontname="china-s")
                    result = await self.ask("更换电池", "更换电池多少钱？", pdf.tobytes())
                self.assertEqual([match["page"] for match in result["matches"]], [1])
                if expected_answer:
                    self.assertEqual(result["citations"], [1])
                    self.assertRegex(result["answer"], expected_answer)
                else:
                    self.assertEqual(result["citations"], [])
                    self.assertEqual(result["answer"], "未能根据检索片段生成带页码的回答。")

    async def test_chinese_wrapped_keyword_and_citation(self):
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((30, 30), "项目参加人数为5人。", fontname="china-s")
            pdf.new_page().insert_text(
                (30, 30), "项目\n预算为12小时。", fontname="china-s"
            )
            result = await self.ask("项目预算", "项目预算是多少小时？", pdf.tobytes())
        self.assertEqual([match["page"] for match in result["matches"]], [2])
        self.assertIn("项目\n预算", result["matches"][0]["text"])
        self.assertEqual(result["citations"], [2])
        self.assertIn("12", result["answer"])

    async def test_paraphrase_search_modes(self):
        with pymupdf.open() as pdf:
            for text in ("退货期限只是索引标题。", "商品可在签收后七天内寄回。"):
                pdf.new_page().insert_text((30, 30), text, fontname="china-s")
            content = pdf.tobytes()

        # 第 2 页才包含退货规则，第 1 页仅复用了查询词。
        for vector_search in (False, True):
            for query, expected_page in [("退货期限", 1), ("七天内寄回", 2)]:
                with self.subTest(vector_search=vector_search, query=query):
                    result = await self.ask(query, "", content, vector_search=vector_search)
                    self.assertEqual(
                        [match["page"] for match in result["matches"]], [expected_page]
                    )

        result = await self.ask("退货期限", "退货期限是多少？", content, semantic_search=True)
        self.assertEqual(result["matches"][0]["page"], 2)
        self.assertEqual(result["citations"], [2])
        self.assertRegex(result["answer"], r"七\s*天|7\s*天")

        missing = await self.ask("", "客服电话是多少？", content, semantic_search=True)
        self.assertEqual(missing["matches"], [])
        self.assertEqual(missing["citations"], [])
        self.assertEqual(missing["answer"], "文档中未检索到可用于回答的片段。")


if __name__ == "__main__":
    unittest.main()
