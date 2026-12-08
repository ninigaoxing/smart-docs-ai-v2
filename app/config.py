"""集中读取环境变量配置。

为什么单独放一个文件？
- 之前 ``main.py`` 和 ``document_store.py`` 各自散落 ``os.getenv``，配置项不集中，
  也没有默认值说明。
- 这里把可调参数收在一起，并支持从项目根目录的 ``.env`` 读取，便于本地开发。
- 不引入 pydantic-settings 等额外依赖，用标准库 dataclass 实现同样效果。

数据流：环境变量（或 .env 文件） → ``get_settings()`` → 各模块按需读取。
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path | None = None) -> None:
    """把 ``.env`` 里的 ``KEY=VALUE`` 读进 ``os.environ``。

    已存在的环境变量优先，不会被文件覆盖；这样命令行临时设置
    （例如 ``$env:DEEPSEEK_API_KEY=...``）始终生效。
    """
    env_path = Path(path) if path else PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """应用全部可配置项及其默认值（默认值面向本机开发）。"""

    # ---- 本机 Ollama：嵌入与降级问答 ----
    ollama_url: str = "http://127.0.0.1:11434"
    embedding_model: str = "bge-m3"
    embedding_dim: int = 1024
    ollama_chat_model: str = "qwen2.5:1.5b"

    # ---- Qdrant 向量库 ----
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection: str = "smartdocs_chunks_v1"
    qdrant_alias: str = "smartdocs_chunks"

    # ---- DeepSeek 主问答（可选，密钥只从环境变量读取）----
    deepseek_url: str = "https://api.deepseek.com/v1/chat/completions"
    deepseek_model: str = "deepseek-flash"
    deepseek_api_key: str = field(default="", repr=False)
    answer_max_tokens: int = 2048
    answer_timeout: float = 60.0

    # ---- 检索与重排开关 ----
    retrieval_mode: str = "legacy"  # legacy | dense | bm25 | hybrid
    rerank_mode: str = "llm"  # llm | cross-encoder | none

    # ---- 存储 ----
    database_path: str = ""

    # ---- 健康检查超时（秒）----
    health_timeout: float = 2.0


def get_settings() -> Settings:
    """读取 .env 后返回当前配置。每次调用都重新读环境变量，便于测试改值。"""
    load_dotenv()
    return Settings(
        ollama_url=_env("SMARTDOCS_OLLAMA_URL", "http://127.0.0.1:11434"),
        embedding_model=_env("SMARTDOCS_EMBEDDING_MODEL", "bge-m3"),
        embedding_dim=_env_int("SMARTDOCS_EMBEDDING_DIM", 1024),
        ollama_chat_model=_env("SMARTDOCS_OLLAMA_CHAT_MODEL", "qwen2.5:1.5b"),
        qdrant_url=_env("SMARTDOCS_QDRANT_URL", "http://127.0.0.1:6333"),
        qdrant_collection=_env("SMARTDOCS_QDRANT_COLLECTION", "smartdocs_chunks_v1"),
        qdrant_alias=_env("SMARTDOCS_QDRANT_ALIAS", "smartdocs_chunks"),
        deepseek_url=_env(
            "SMARTDOCS_DEEPSEEK_URL", "https://api.deepseek.com/v1/chat/completions"
        ),
        deepseek_model=_env("SMARTDOCS_DEEPSEEK_MODEL", "deepseek-flash"),
        deepseek_api_key=_env("DEEPSEEK_API_KEY", ""),
        answer_max_tokens=_env_int("SMARTDOCS_ANSWER_MAX_TOKENS", 2048),
        answer_timeout=_env_float("SMARTDOCS_ANSWER_TIMEOUT", 60.0),
        retrieval_mode=_env("SMARTDOCS_RETRIEVAL_MODE", "legacy"),
        rerank_mode=_env("SMARTDOCS_RERANK_MODE", "llm"),
        database_path=_env("SMARTDOCS_DATABASE_PATH", ""),
        health_timeout=_env_float("SMARTDOCS_HEALTH_TIMEOUT", 2.0),
    )
