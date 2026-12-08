import argparse
import os

import httpx
import uvicorn

from main import EMBEDDING_MODEL


def ollama_status(required_models):
    try:
        result = httpx.get("http://127.0.0.1:11434/api/tags", timeout=3, trust_env=False)
        result.raise_for_status()
        installed = {entry["name"] for entry in result.json()["models"]}
    except httpx.HTTPError:
        return "未能访问本机 Ollama。可以管理文档，使用模型前请启动并检查 Ollama。"
    except (KeyError, TypeError, ValueError):
        return "无法读取 Ollama 模型列表，问答前请核对本机模型。"

    missing = [model for model in required_models if model not in installed]
    if missing:
        return f"本机缺少模型：{', '.join(missing)}。使用对应功能前请下载模型。"
    return "本机 Ollama 已就绪，问答和语义检索模型均已安装。"


def main():
    parser = argparse.ArgumentParser(description="启动 SmartDocs AI 本机演示。")
    parser.add_argument("--port", type=int, default=8002, help="工作台监听端口")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("端口必须在 1 到 65535 之间。")

    chat_model = os.getenv("SMARTDOCS_LLM_MODEL", "qwen2.5:1.5b")
    print(ollama_status((chat_model, EMBEDDING_MODEL)), flush=True)
    print(f"启动完成后打开工作台：http://127.0.0.1:{args.port}/app", flush=True)
    uvicorn.run("main:app", host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
