"""可插拔重排：none / llm / cross-encoder。

- ``none``：原样返回，保证检索链路默认可用；
- ``llm``：异步版本 ``rerank_llm``，用 DeepSeek（未配置时用本机 Ollama）排序；
- ``cross-encoder``：依赖额外模型，按需实现。
"""

import json

from .answer import ModelCallError, _request


def rerank(query, candidates, *, mode="none", **options):
    """同步入口：只处理 none；llm 请用异步的 ``rerank_llm``。"""
    if mode in (None, "", "none"):
        return list(candidates)
    if mode == "cross-encoder":
        raise NotImplementedError("cross-encoder 重排尚未接入")
    if mode == "llm":
        # 同步调用没有事件循环，安全退化；异步链路请直接用 rerank_llm。
        return list(candidates)
    raise ValueError(f"未知的 rerank 模式: {mode}")


async def _call_rerank_model(settings, messages, response_format, client):
    payload = {"messages": messages, "response_format": response_format}
    reply = None
    if settings.deepseek_api_key:
        for _ in range(2):
            try:
                reply = await _request(
                    settings.deepseek_url,
                    settings.deepseek_model,
                    settings.deepseek_api_key,
                    payload,
                    settings,
                    client,
                )
                break
            except ModelCallError as error:
                if not error.retryable:
                    break
    if reply is None:
        ollama_url = settings.ollama_url.rstrip("/") + "/v1/chat/completions"
        try:
            reply = await _request(
                ollama_url,
                settings.ollama_chat_model,
                "",
                payload,
                settings,
                client,
            )
        except ModelCallError:
            return None
    return reply


async def rerank_llm(query, candidates, *, settings=None, client=None, top_n=20):
    """让 LLM 给候选排序；任何失败都退化为原顺序，不阻断检索。"""
    from ..config import get_settings

    settings = settings or get_settings()
    candidates = list(candidates)[:top_n]
    if len(candidates) <= 1:
        return list(candidates)

    ids = [item["id"] for item in candidates]
    messages = [
        {
            "role": "system",
            "content": (
                "Rank the candidate passages by how directly they support answering the question. "
                'Return a JSON object {"order": [...]} listing candidate ids, most relevant first.'
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "question": query,
                    "candidates": [
                        {"id": item["id"], "text": (item.get("text") or "")[:300]}
                        for item in candidates
                    ],
                },
                ensure_ascii=False,
            ),
        },
    ]
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "rerank_order",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "order": {
                        "type": "array",
                        "items": {"type": "string", "enum": ids},
                    }
                },
                "required": ["order"],
                "additionalProperties": False,
            },
        },
    }
    reply = await _call_rerank_model(settings, messages, response_format, client)
    order = reply.get("order") if isinstance(reply, dict) else None
    if not isinstance(order, list):
        return list(candidates)

    by_id = {item["id"]: item for item in candidates}
    ordered = [by_id[key] for key in order if key in by_id]
    seen = {item["id"] for item in ordered}
    ordered.extend(item for item in candidates if item["id"] not in seen)
    return ordered
