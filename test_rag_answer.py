"""Stage 2 问答层测试：用假 HTTP 客户端覆盖主模型、重试、降级与引用校验。"""

import dataclasses
import json
import unittest

import httpx

from app.config import get_settings
from app.rag.answer import INSUFFICIENT, build_response_format, generate_answer


class FakeResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                "error", request=httpx.Request("POST", "http://test"), response=self
            )

    def json(self):
        return self._payload


class FakeClient:
    """按预设顺序返回响应，并记录每次请求。"""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def post(self, url, headers=None, json=None):
        self.calls.append({"url": url, "headers": headers or {}, "json": json})
        if not self.responses:
            raise AssertionError("没有更多预设响应")
        return self.responses.pop(0)


def model_reply(answer, citations):
    content = json.dumps(
        {"answer": answer, "citations": citations}, ensure_ascii=False
    )
    return FakeResponse(200, {"choices": [{"message": {"content": content}}]})


EN_SOURCES = [
    {"page": 1, "text": "Shipping takes 3 business days."},
    {"page": 2, "text": "Refunds are available within 14 days of purchase."},
]


def settings_with_key():
    return dataclasses.replace(get_settings(), deepseek_api_key="sk-test")


class AnswerTests(unittest.IsolatedAsyncioTestCase):
    async def test_deepseek_success(self):
        settings = settings_with_key()
        client = FakeClient([model_reply("14 days", [2])])
        result = await generate_answer(
            "How long do refunds take?", EN_SOURCES, settings=settings, client=client
        )
        self.assertEqual(result["model_used"], settings.deepseek_model)
        self.assertFalse(result["fallback_used"])
        self.assertEqual(result["citations"], [2])
        self.assertEqual(len(client.calls), 1)
        self.assertTrue(client.calls[0]["url"].startswith("https://api.deepseek.com"))
        self.assertEqual(
            client.calls[0]["headers"]["Authorization"], "Bearer sk-test"
        )

    async def test_retry_then_fallback_to_ollama(self):
        settings = settings_with_key()
        client = FakeClient(
            [
                FakeResponse(500, {}),
                FakeResponse(500, {}),
                model_reply("14 days", [2]),
            ]
        )
        result = await generate_answer(
            "How long do refunds take?", EN_SOURCES, settings=settings, client=client
        )
        self.assertEqual(result["model_used"], settings.ollama_chat_model)
        self.assertTrue(result["fallback_used"])
        self.assertEqual(len(client.calls), 3)
        self.assertTrue(client.calls[-1]["url"].startswith("http://127.0.0.1:11434"))

    async def test_non_retryable_error_falls_back_without_retry(self):
        settings = settings_with_key()
        client = FakeClient([FakeResponse(400, {}), model_reply("14 days", [2])])
        result = await generate_answer(
            "How long do refunds take?", EN_SOURCES, settings=settings, client=client
        )
        self.assertTrue(result["fallback_used"])
        self.assertEqual(len(client.calls), 2)

    async def test_no_key_goes_straight_to_ollama(self):
        settings = dataclasses.replace(get_settings(), deepseek_api_key="")
        client = FakeClient([model_reply("14 days", [2])])
        result = await generate_answer(
            "How long do refunds take?", EN_SOURCES, settings=settings, client=client
        )
        self.assertEqual(result["model_used"], settings.ollama_chat_model)
        self.assertFalse(result["fallback_used"])
        self.assertEqual(len(client.calls), 1)

    async def test_insufficient_evidence(self):
        settings = settings_with_key()
        client = FakeClient([model_reply("Insufficient evidence", [])])
        result = await generate_answer(
            "客服电话是多少？", EN_SOURCES, settings=settings, client=client
        )
        self.assertEqual(result["answer"], INSUFFICIENT)
        self.assertEqual(result["citations"], [])

    async def test_citation_outside_sources_is_rejected(self):
        settings = settings_with_key()
        client = FakeClient([model_reply("Refund is 14 days.", [1, 9])])
        with self.assertRaises(ValueError):
            await generate_answer(
                "How long do refunds take?",
                EN_SOURCES,
                settings=settings,
                client=client,
            )

    async def test_irrelevant_page_is_dropped_by_number_check(self):
        settings = settings_with_key()
        client = FakeClient([model_reply("Refunds are available within 14 days.", [1, 2])])
        result = await generate_answer(
            "How long do refunds take?", EN_SOURCES, settings=settings, client=client
        )
        # 第 1 页只有 3 business days，与回答的 14 天对不上，应被剔除。
        self.assertEqual(result["citations"], [2])

    async def test_chinese_number_is_compared_across_forms(self):
        settings = settings_with_key()
        sources = [
            {"page": 1, "text": "退货期限只是索引标题。"},
            {"page": 2, "text": "商品可在签收后七天内寄回。"},
        ]
        client = FakeClient([model_reply("签收后 7 天内。", [1, 2])])
        result = await generate_answer(
            "退货期限是多少？", sources, settings=settings, client=client
        )
        self.assertEqual(result["citations"], [2])

    def test_response_format_limits_citations(self):
        schema = build_response_format([1, 2])
        items = schema["json_schema"]["schema"]["properties"]["citations"]["items"]
        self.assertEqual(items["enum"], [1, 2])
        self.assertEqual(items["type"], "integer")


if __name__ == "__main__":
    unittest.main()
