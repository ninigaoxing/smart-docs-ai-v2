"""一键自检：检查本机模型、运行回归测试，再跑各已安装问答模型的专项评估。"""

import argparse
import asyncio
import subprocess
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent
CHAT_MODELS = ("qwen2.5:1.5b", "smartdocs-qwen25:3b")
EMBEDDING_MODEL = "qwen3-embedding:0.6b"


def installed_models():
    try:
        reply = httpx.get("http://127.0.0.1:11434/api/tags", timeout=5, trust_env=False)
        reply.raise_for_status()
        return {entry["name"] for entry in reply.json()["models"]}
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        return None


def run_subprocess(command, timeout, label):
    """带超时地跑子进程：卡住时报告原因，而不是让整轮自检无限挂起。"""
    try:
        completed = subprocess.run(command, cwd=ROOT, timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"{label}超过 {timeout} 秒未结束，已中止。")
        return False
    return completed.returncode == 0


def run_tests():
    return run_subprocess(
        [sys.executable, "-B", "-X", "utf8", "-m", "unittest", "test_document_qa"],
        timeout=600,
        label="回归测试",
    )


async def run_evaluations(models):
    from evaluate_document_qa import run_evaluation

    results = {}
    for model in models:
        results[model] = await run_evaluation(model)
    return results


def main():
    # 子进程直接写标准输出，父进程按行刷新才能保持正确顺序。
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description="运行 SmartDocs AI 的全部自检。")
    parser.add_argument("--models", nargs="+", help="只评估指定模型")
    parser.add_argument("--demo", action="store_true", help="追加冷启动端到端演示复测")
    args = parser.parse_args()

    phases = 4 if args.demo else 3
    print(f"=== 1/{phases} 检查本机 Ollama 与模型 ===")
    available = installed_models()
    requested = args.models or list(CHAT_MODELS)
    models = []
    if available is None:
        print("未能访问本机 Ollama。问答和评估会失败，请先启动 Ollama 再重试。")
    else:
        print(f"本机已安装 {len(available)} 个模型。")
        if EMBEDDING_MODEL not in available:
            print(f"缺少语义检索模型：{EMBEDDING_MODEL}")
        models = [model for model in requested if model in available]
        skipped = [model for model in requested if model not in available]
        if skipped:
            print(f"跳过未安装的问答模型：{', '.join(skipped)}")

    print(f"\n=== 2/{phases} 回归测试 ===")
    tests_ok = run_tests()

    print(f"\n=== 3/{phases} 专项评估 ===")
    if models:
        eval_results = asyncio.run(run_evaluations(models))
    else:
        eval_results = {}
        print("没有可评估的问答模型，跳过。")

    demo_ok = True
    if args.demo:
        print(f"\n=== 4/{phases} 冷启动演示复测 ===")
        demo_ok = run_subprocess(
            [sys.executable, "-B", "-X", "utf8", "demo_check.py"],
            timeout=300,
            label="冷启动演示复测",
        )

    print("\n=== 汇总 ===")
    print(f"回归测试：{'通过' if tests_ok else '失败'}")
    for model, ok in eval_results.items():
        print(f"评估 {model}：{'通过' if ok else '失败'}")
    if not eval_results:
        print("评估：未执行")
    if args.demo:
        print(f"冷启动演示：{'通过' if demo_ok else '失败'}")

    success = tests_ok and bool(eval_results) and all(eval_results.values()) and demo_ok
    print(f"结果：{'全部通过' if success else '存在失败'}")
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
