"""依赖健康检查：Qdrant / Ollama / DeepSeek。

设计原则：
- 只做轻量探测，超时短，不阻塞页面；
- 任何依赖不可达都返回结构化结果，而不是抛 500；
- DeepSeek 只检查密钥是否配置，不真正发请求，避免消耗额度。

/health 的返回值示例::

    {
      "status": "degraded",
      "dependencies": {
        "qdrant": {"ok": false, "detail": "ConnectError: ..."},
        "ollama": {"ok": true, "version": "0.40.21"},
        "deepseek": {"configured": false, "model": "deepseek-flash"}
      }
    }
"""

import asyncio
import os

import httpx

from .config import Settings, get_settings


def _error_detail(exc: Exception) -> str:
    message = str(exc).strip()
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


async def check_qdrant(settings: Settings) -> dict:
    """访问 Qdrant REST 的 /collections，确认服务在线并返回集合列表。"""
    url = settings.qdrant_url.rstrip("/") + "/collections"
    try:
        async with httpx.AsyncClient(timeout=settings.health_timeout) as client:
            response = await client.get(url)
            response.raise_for_status()
            payload = response.json()
    except Exception as exc:  # 连接失败、超时、非 2xx 或返回格式异常都记为不可用
        return {"ok": False, "detail": _error_detail(exc)}
    collections = payload.get("result", {}).get("collections", [])
    names = [item.get("name") for item in collections if isinstance(item, dict)]
    return {"ok": True, "collection_count": len(names), "collections": names}


async def check_ollama(settings: Settings) -> dict:
    """访问 Ollama 的 /api/version，确认本机模型服务在线。"""
    url = settings.ollama_url.rstrip("/") + "/api/version"
    try:
        async with httpx.AsyncClient(timeout=settings.health_timeout) as client:
            response = await client.get(url)
            response.raise_for_status()
            payload = response.json()
    except Exception as exc:
        return {"ok": False, "detail": _error_detail(exc)}
    return {"ok": True, "version": payload.get("version")}


def check_deepseek(settings: Settings) -> dict:
    """只检查密钥是否配置；健康检查不调用付费接口。"""
    configured = bool(os.getenv("DEEPSEEK_API_KEY", "").strip())
    return {"configured": configured, "model": settings.deepseek_model}


async def dependency_health() -> dict:
    """汇总三个依赖的状态；Qdrant 或 Ollama 不可用记为 degraded。"""
    settings = get_settings()
    qdrant, ollama = await asyncio.gather(
        check_qdrant(settings), check_ollama(settings)
    )
    deepseek = check_deepseek(settings)
    dependencies = {"qdrant": qdrant, "ollama": ollama, "deepseek": deepseek}
    healthy = bool(qdrant.get("ok")) and bool(ollama.get("ok"))
    return {"status": "ok" if healthy else "degraded", "dependencies": dependencies}
