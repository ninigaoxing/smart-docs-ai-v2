"""Stage 3 评测：5 组检索模式对比 + 可选答案指标，输出 JSON / Markdown 报告。

用法：
    python eval/evaluate_rag.py                 # 检索指标（5 组模式）
    python eval/evaluate_rag.py --skip-rerank   # 跳过 hybrid+rerank，快速跑
    python eval/evaluate_rag.py --answers       # 额外跑答案指标（引用/术语/弃答/延迟）

检索指标：Recall@5、Recall@10、MRR、nDCG@5。
答案指标：citation precision / recall / exact-match、answer term pass、abstention accuracy、P95 延迟。

环境：需要本机 Ollama 提供嵌入（默认 11434）。Qdrant 使用 `:memory:`，不依赖服务端。
"""

import argparse
import asyncio
import json
import math
import sys
import time
import uuid
from collections import Counter
from datetime import datetime
from math import sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
from qdrant_client.models import (  # noqa: E402
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.config import get_settings  # noqa: E402
from app.rag.answer import generate_answer  # noqa: E402
from app.rag.bm25 import BM25Index  # noqa: E402
from app.rag.chunking import chunk_pages  # noqa: E402
from app.rag.embedding import embed_query, embed_texts  # noqa: E402
from app.rag.hybrid import reciprocal_rank_fusion  # noqa: E402
from app.rag.rerank import rerank_llm  # noqa: E402
from app.rag.vector_store import NAMESPACE, make_client  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
DATASET = EVAL_DIR / "dataset.json"
REPORTS = EVAL_DIR / "reports"
MODES = ("legacy", "dense", "bm25", "hybrid", "hybrid_rerank")
METRICS = ("recall@5", "recall@10", "mrr", "ndcg@5")


def point_uuid(key):
    return str(uuid.uuid5(NAMESPACE, key))


def chunk_key(chunk):
    return f"{chunk['case_id']}:{chunk['document_id']}:{chunk['chunk_index']}"


def normalize(text):
    return " ".join((text or "").casefold().split())


def load_dataset():
    return json.loads(DATASET.read_text(encoding="utf-8"))


def build_chunks(cases):
    chunks = []
    for case in cases:
        for document in case["documents"]:
            pages = [
                {"page": index + 1, "text": text}
                for index, text in enumerate(document["pages"])
            ]
            for chunk in chunk_pages(pages):
                chunks.append(
                    {
                        **chunk,
                        "case_id": case["id"],
                        "document_id": document["id"],
                        "filename": document["filename"],
                    }
                )
    return chunks


def character_vector(text, width):
    return Counter(text[index:index + width] for index in range(len(text) - width + 1))


def legacy_items(chunks, query, limit=30):
    """旧版默认检索：字符二元组余弦相似度。"""
    keyword = query.casefold()
    if not keyword:
        return []
    width = min(2, len(keyword))
    query_vector = character_vector(keyword, width)
    query_norm = sqrt(sum(amount ** 2 for amount in query_vector.values()))
    if not query_norm:
        return []
    hits = []
    for chunk in chunks:
        text = chunk["text"].casefold()
        vector = character_vector(text, width)
        dot = sum(amount * vector[part] for part, amount in query_vector.items())
        if not dot:
            continue
        chunk_norm = sqrt(sum(amount ** 2 for amount in vector.values()))
        if chunk_norm:
            hits.append({**chunk, "score": dot / (query_norm * chunk_norm)})
    hits.sort(key=lambda item: item["score"], reverse=True)
    return hits[:limit]


def dense_items(points):
    items = []
    for point in points:
        payload = point.payload or {}
        items.append(
            {
                "id": payload.get("chunk_key"),
                "document_id": payload.get("document_id"),
                "page": payload.get("page"),
                "text": payload.get("text", ""),
                "score": float(point.score),
            }
        )
    return items


def bm25_items(hits):
    items = []
    for hit in hits:
        chunk = hit["chunk"]
        items.append(
            {
                "id": chunk_key(chunk),
                "document_id": chunk["document_id"],
                "page": chunk["page"],
                "text": chunk["text"],
                "score": float(hit["score"]),
            }
        )
    return items


def unique_pages(items):
    seen = []
    for item in items:
        key = (item["document_id"], item["page"])
        if key not in seen:
            seen.append(key)
    return seen


def metrics_for(ranked, expected_sources):
    expected = {(source["document_id"], source["page"]) for source in expected_sources}
    if not expected:
        return None
    pages = unique_pages(ranked)
    result = {}
    for k in (5, 10):
        hits = len(set(pages[:k]) & expected)
        result[f"recall@{k}"] = hits / len(expected)
    mrr = 0.0
    for index, key in enumerate(pages):
        if key in expected:
            mrr = 1.0 / (index + 1)
            break
    result["mrr"] = mrr
    dcg = sum(
        1.0 / math.log2(index + 2)
        for index, key in enumerate(pages[:5])
        if key in expected
    )
    ideal = sum(1.0 / math.log2(j + 2) for j in range(min(len(expected), 5)))
    result["ndcg@5"] = dcg / ideal if ideal else 0.0
    return result


async def build_dense_index(cases, settings):
    chunks = build_chunks(cases)
    vectors = await embed_texts([chunk["text"] for chunk in chunks], settings=settings)
    client = make_client(settings, location=":memory:")
    client.create_collection(
        "eval",
        vectors_config=VectorParams(
            size=settings.embedding_dim, distance=Distance.COSINE
        ),
    )
    points = [
        PointStruct(
            id=point_uuid(chunk_key(chunk)),
            vector=vector,
            payload={**chunk, "chunk_key": chunk_key(chunk)},
        )
        for chunk, vector in zip(chunks, vectors)
    ]
    client.upsert("eval", points, wait=True)
    return chunks, client


async def evaluate_case(case, chunks, client, settings, skip_rerank):
    expected = case["expected_sources"]
    question = case["question"]
    result = {}

    legacy = legacy_items(chunks, question)
    result["legacy"] = metrics_for(legacy, expected)

    vector = await embed_query(question, settings=settings)
    query_filter = Filter(
        must=[FieldCondition(key="case_id", match=MatchValue(value=case["id"]))]
    )
    points = client.query_points(
        "eval",
        query=vector,
        limit=30,
        with_payload=True,
        query_filter=query_filter,
    ).points
    dense = dense_items(points)
    result["dense"] = metrics_for(dense, expected)

    bm25 = bm25_items(BM25Index(chunks).search(question, limit=30))
    result["bm25"] = metrics_for(bm25, expected)

    fused = reciprocal_rank_fusion([dense, bm25], limit=20)
    result["hybrid"] = metrics_for(fused, expected)

    if skip_rerank:
        reranked = fused
        result["hybrid_rerank"] = None
    else:
        reranked = await rerank_llm(question, fused, settings=settings)
        result["hybrid_rerank"] = metrics_for(reranked, expected)

    return result, reranked


def aggregate(rows):
    summary = {}
    for mode in MODES:
        available = [row[mode] for row in rows if row[mode] is not None]
        entry = {"cases": len(available)}
        for metric in METRICS:
            entry[metric] = (
                sum(item[metric] for item in available) / len(available)
                if available
                else 0.0
            )
        summary[mode] = entry
    return summary


async def evaluate_answers(cases, retrieved, settings):
    rows = []
    latencies = []
    for case in cases:
        matches = retrieved.get(case["id"], [])[:5]
        multi_document = len(case["documents"]) > 1
        if multi_document:
            for match in matches:
                match["citation_key"] = f"d{match['document_id']}p{match['page']}"
            expected_keys = [
                f"d{source['document_id']}p{source['page']}"
                for source in case["expected_sources"]
            ]
        else:
            expected_keys = [source["page"] for source in case["expected_sources"]]

        started = time.perf_counter()
        try:
            result = await generate_answer(
                case["question"],
                matches,
                multi_document=multi_document,
                settings=settings,
            )
            predicted = result["citations"]
            answer = result["answer"]
            model_used = result["model_used"]
            fallback_used = result["fallback_used"]
            error = None
        except Exception as exc:  # noqa: BLE001
            predicted, answer, model_used, fallback_used = [], "", None, False
            error = f"{type(exc).__name__}: {exc}"
        elapsed = time.perf_counter() - started
        latencies.append(elapsed)

        compact = "".join((answer or "").split()).casefold()
        row = {
            "id": case["id"],
            "model_used": model_used,
            "fallback_used": fallback_used,
            "predicted": predicted,
            "expected": expected_keys,
            "answer": answer,
            "latency_s": round(elapsed, 3),
            "error": error,
        }
        if expected_keys:
            expected_set = set(expected_keys)
            predicted_set = set(predicted)
            row["citation_precision"] = (
                len(predicted_set & expected_set) / len(predicted_set)
                if predicted_set
                else 0.0
            )
            row["citation_recall"] = len(predicted_set & expected_set) / len(expected_set)
            row["citation_exact"] = predicted_set == expected_set
            row["term_pass"] = all(
                any(alternative.casefold() in compact for alternative in group)
                for group in case["expected_terms"]
            )
        else:
            row["abstained"] = len(predicted) == 0
        rows.append(row)
    return rows, latencies


def answer_summary(rows, latencies):
    answerable = [row for row in rows if "citation_precision" in row]
    unanswerable = [row for row in rows if "abstained" in row]
    summary = {
        "answerable_cases": len(answerable),
        "unanswerable_cases": len(unanswerable),
        "citation_precision": (
            sum(row["citation_precision"] for row in answerable) / len(answerable)
            if answerable
            else 0.0
        ),
        "citation_recall": (
            sum(row["citation_recall"] for row in answerable) / len(answerable)
            if answerable
            else 0.0
        ),
        "citation_exact_match": (
            sum(1 for row in answerable if row["citation_exact"]) / len(answerable)
            if answerable
            else 0.0
        ),
        "answer_term_pass": (
            sum(1 for row in answerable if row["term_pass"]) / len(answerable)
            if answerable
            else 0.0
        ),
        "abstention_accuracy": (
            sum(1 for row in unanswerable if row["abstained"]) / len(unanswerable)
            if unanswerable
            else 0.0
        ),
        "errors": sum(1 for row in rows if row["error"]),
    }
    if latencies:
        ordered = sorted(latencies)
        index = max(0, math.ceil(0.95 * len(ordered)) - 1)
        summary["latency_p95_s"] = round(ordered[index], 3)
        summary["latency_mean_s"] = round(sum(latencies) / len(latencies), 3)
    return summary


def to_markdown(report):
    lines = ["# SmartDocs RAG 评测报告", ""]
    lines.append(f"- 生成时间：{report['generated_at']}")
    lines.append(f"- 用例数：{report['case_count']}（可回答 {report['answerable_count']}）")
    lines.append(f"- 嵌入模型：`{report['embedding_model']}`")
    lines.append(f"- 答案模型：`{report['answer_model']}`")
    lines.append(f"- 重排：`{report['rerank_mode']}`")
    lines.append("")

    lines.append("## 检索指标（按真实来源页计算）")
    lines.append("")
    lines.append("| 模式 | 用例 | Recall@5 | Recall@10 | MRR | nDCG@5 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for mode in MODES:
        entry = report["retrieval"][mode]
        if entry is None or entry["cases"] == 0:
            lines.append(f"| {mode} | 0 | - | - | - | - |")
            continue
        lines.append(
            "| {mode} | {cases} | {r5:.3f} | {r10:.3f} | {mrr:.3f} | {ndcg:.3f} |".format(
                mode=mode,
                cases=entry["cases"],
                r5=entry["recall@5"],
                r10=entry["recall@10"],
                mrr=entry["mrr"],
                ndcg=entry["ndcg@5"],
            )
        )
    lines.append("")

    if report.get("retrieval_by_language"):
        lines.append("### 按语言（hybrid 模式）")
        lines.append("")
        lines.append("| 语言 | 用例 | Recall@5 | Recall@10 | MRR | nDCG@5 |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for language, modes in report["retrieval_by_language"].items():
            hybrid = modes.get("hybrid") or {}
            if not hybrid or hybrid.get("cases", 0) == 0:
                lines.append(f"| {language} | 0 | - | - | - | - |")
                continue
            lines.append(
                "| {language} | {cases} | {r5:.3f} | {r10:.3f} | {mrr:.3f} | {ndcg:.3f} |".format(
                    language=language,
                    cases=hybrid["cases"],
                    r5=hybrid["recall@5"],
                    r10=hybrid["recall@10"],
                    mrr=hybrid["mrr"],
                    ndcg=hybrid["ndcg@5"],
                )
            )
        lines.append("")

    if report.get("answers"):
        answers = report["answers"]
        lines.append("## 答案指标")
        lines.append("")
        lines.append(
            "| 指标 | 值 |\n| --- | ---: |\n"
            f"| citation precision | {answers['citation_precision']:.3f} |\n"
            f"| citation recall | {answers['citation_recall']:.3f} |\n"
            f"| citation exact-match | {answers['citation_exact_match']:.3f} |\n"
            f"| answer term pass | {answers['answer_term_pass']:.3f} |\n"
            f"| abstention accuracy | {answers['abstention_accuracy']:.3f} |\n"
            f"| 错误数 | {answers['errors']} |\n"
        )
        if "latency_p95_s" in answers:
            lines.append(f"| P95 延迟 | {answers['latency_p95_s']} s |")
            lines.append(f"| 平均延迟 | {answers['latency_mean_s']} s |")
        lines.append("")

    if report.get("answers_by_language"):
        lines.append("### 答案指标（按语言）")
        lines.append("")
        lines.append(
            "| 语言 | 可回答 | precision | recall | exact | term pass | abstention |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for language, entry in report["answers_by_language"].items():
            lines.append(
                "| {language} | {answerable} | {precision:.3f} | {recall:.3f} | "
                "{exact:.3f} | {term:.3f} | {abstain:.3f} |".format(
                    language=language,
                    answerable=entry["answerable_cases"],
                    precision=entry["citation_precision"],
                    recall=entry["citation_recall"],
                    exact=entry["citation_exact_match"],
                    term=entry["answer_term_pass"],
                    abstain=entry["abstention_accuracy"],
                )
            )
        lines.append("")

    lines.append("## 说明")
    lines.append("")
    lines.append("- `legacy` 为旧版关键词子串检索，作为基线。")
    lines.append("- `dense` / `bm25` / `hybrid` 共用同一批片段；`hybrid` 为 RRF 融合。")
    lines.append("- `hybrid_rerank` 在 RRF 后用 LLM 重排；未配置 DeepSeek 时用本机 Ollama。")
    lines.append("- 检索指标只统计可回答用例；不可回答用例不计入 Recall。")
    return "\n".join(lines) + "\n"


async def main():
    parser = argparse.ArgumentParser(description="Stage 3 RAG 评测")
    parser.add_argument("--skip-rerank", action="store_true", help="跳过 hybrid+rerank")
    parser.add_argument("--answers", action="store_true", help="额外计算答案指标")
    parser.add_argument("--only", nargs="*", help="只跑指定用例 id")
    args = parser.parse_args()

    settings = get_settings()
    cases = load_dataset()
    if args.only:
        cases = [case for case in cases if case["id"] in set(args.only)]

    print(f"用例数：{len(cases)}；嵌入模型：{settings.embedding_model}")
    started = time.perf_counter()
    chunks, client = await build_dense_index(cases, settings)
    print(f"已嵌入 {len(chunks)} 个片段（{time.perf_counter() - started:.1f}s）")

    chunks_by_case = {}
    for chunk in chunks:
        chunks_by_case.setdefault(chunk["case_id"], []).append(chunk)

    rows = []
    retrieved = {}
    for position, case in enumerate(cases, start=1):
        result, reranked = await evaluate_case(
            case,
            chunks_by_case[case["id"]],
            client,
            settings,
            args.skip_rerank,
        )
        rows.append(result)
        retrieved[case["id"]] = reranked
        print(f"  [{position}/{len(cases)}] {case['id']}")

    retrieval = aggregate(rows)
    retrieval_by_language = {}
    for language in sorted({case["language"] for case in cases}):
        indices = [index for index, case in enumerate(cases) if case["language"] == language]
        retrieval_by_language[language] = aggregate([rows[index] for index in indices])

    answers = None
    answers_by_language = None
    if args.answers:
        print("计算答案指标……")
        answer_rows, latencies = await evaluate_answers(cases, retrieved, settings)
        answers = answer_summary(answer_rows, latencies)
        language_of = {case["id"]: case["language"] for case in cases}
        answers_by_language = {}
        for language in sorted(set(language_of.values())):
            subset = [
                row for row in answer_rows if language_of.get(row["id"]) == language
            ]
            answers_by_language[language] = answer_summary(
                subset, [row["latency_s"] for row in subset]
            )

    report = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "case_count": len(cases),
        "answerable_count": sum(1 for case in cases if case["answerable"]),
        "embedding_model": settings.embedding_model,
        "answer_model": settings.deepseek_model if settings.deepseek_api_key else settings.ollama_chat_model,
        "rerank_mode": "llm" if not args.skip_rerank else "none",
        "retrieval": retrieval,
        "retrieval_by_language": retrieval_by_language,
        "per_case": rows,
        "answers": answers,
        "answers_by_language": answers_by_language,
    }

    REPORTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d")
    (REPORTS / f"report-{stamp}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    markdown = to_markdown(report)
    (REPORTS / f"report-{stamp}.md").write_text(markdown, encoding="utf-8")

    print("\n" + markdown)
    print("报告：", REPORTS / f"report-{stamp}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
