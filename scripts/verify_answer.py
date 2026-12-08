"""Stage 2 验收：用真实 HTTP 跑通英文 / 中文 / 无依据 / 降级四条路径。

用法：
    $env:DEEPSEEK_API_KEY = '...'
    python scripts/verify_answer.py

也可以直接从 DSH 凭据文件读取（不落盘、不回显）：
    python scripts/verify_answer.py --credential-file "$env:USERPROFILE\.dsh\.credentials.yaml"
"""

import argparse
import asyncio
import dataclasses
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.rag.answer import generate_answer  # noqa: E402


def read_deepseek_key(path):
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        match = re.match(r"^\s*DEEPSEEK_API_KEY\s*:\s*(.+)$", line)
        if match:
            return match.group(1).strip().strip('"').strip("'")
    return None


EN_SOURCES = [
    {"page": 1, "text": "Shipping takes 3 business days."},
    {"page": 2, "text": "Refunds are available within 14 days of purchase."},
]
CN_SOURCES = [
    {"page": 1, "text": "退货期限只是索引标题。"},
    {"page": 2, "text": "商品可在签收后七天内寄回。"},
]


async def show(title, question, matches, settings):
    result = await generate_answer(question, matches, settings=settings)
    print(f"\n== {title} ==")
    print(f"model_used={result['model_used']}  fallback_used={result['fallback_used']}")
    print(f"answer={result['answer']}")
    print(f"citations={result['citations']}")
    return result


def report(name, passed, detail=""):
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    return passed


async def main():
    parser = argparse.ArgumentParser(description="Stage 2 问答四条路径验收")
    parser.add_argument("--credential-file", help="从 DSH 凭据文件读取 DEEPSEEK_API_KEY")
    args = parser.parse_args()

    if args.credential_file:
        key = read_deepseek_key(args.credential_file)
        if key:
            os.environ["DEEPSEEK_API_KEY"] = key
        else:
            print("警告：凭据文件里没有找到 DEEPSEEK_API_KEY")

    settings = get_settings()
    if not settings.deepseek_api_key:
        print("警告：未设置 DEEPSEEK_API_KEY，主问答会直接走 Ollama。")

    checks = []

    english = await show("英文：退款期限", "How long do refunds take?", EN_SOURCES, settings)
    checks.append(
        report(
            "英文回答含 14 且引用第 2 页",
            "14" in english["answer"] and english["citations"] == [2],
            f"answer={english['answer']!r}",
        )
    )

    chinese = await show("中文：退货期限", "退货期限是多少？", CN_SOURCES, settings)
    checks.append(
        report(
            "中文回答含“七”且引用第 2 页",
            ("七" in chinese["answer"] or "7" in chinese["answer"])
            and chinese["citations"] == [2],
            f"answer={chinese['answer']!r}",
        )
    )

    no_evidence = await show("无依据：客服电话", "客服电话是多少？", EN_SOURCES, settings)
    checks.append(
        report(
            "无依据问题不返回引用",
            no_evidence["citations"] == [],
            f"citations={no_evidence['citations']}",
        )
    )

    if settings.deepseek_api_key:
        broken = dataclasses.replace(
            settings, deepseek_api_key="sk-invalid-for-fallback-test"
        )
        fallback = await show(
            "降级：DeepSeek 鉴权失败 → Ollama",
            "How long do refunds take?",
            EN_SOURCES,
            broken,
        )
        checks.append(
            report(
                "主模型失败后降级到 Ollama",
                fallback["fallback_used"]
                and fallback["model_used"] == settings.ollama_chat_model
                and "14" in fallback["answer"],
                f"model_used={fallback['model_used']}",
            )
        )
    else:
        print("\n跳过降级路径：没有可用密钥来触发主模型失败。")

    print("\n== 汇总 ==")
    print(f"{sum(checks)}/{len(checks)} 项通过")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
