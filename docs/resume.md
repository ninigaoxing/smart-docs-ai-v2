# SmartDocs AI 简历描述（量化版）

## 一句话版本

独立开发生产级 RAG 企业知识库问答系统：Qdrant + BM25 混合检索、RRF 融合与可插拔重排，DeepSeek 主问答 + 本机 Ollama 降级，44 例自建评测集与 5 组指标报告。

## 项目描述

- 基于 FastAPI 的 PDF 知识库：上传、切片、向量入库、跨文档检索、带页码引用。
- 检索层：BM25（jieba）+ Qdrant dense（1024 维）→ RRF → 可插拔 rerank。
- 模型层：DeepSeek API 主问答（JSON Schema 约束），超时 / 5xx / 429 / 鉴权失败重试 1 次后降级本机 Ollama。
- 工程化：幂等 reindex、`/health` 依赖检查、Dockerfile + compose、63 项自动化测试。

## 量化指标（2026-12-08，44 例评测集）

- 检索：hybrid Recall@5 1.000、MRR 0.971、nDCG@5 0.979；旧版字符二元组基线 Recall@5 0.829、MRR 0.814。
- 答案：citation recall 0.943、precision 0.938、exact-match 0.857、answer term pass 0.829、abstention 0.778。
- 性能：问答 P95 1.073 秒、平均 0.873 秒（本机 1.5B 模型 + 本地检索）。
- 测试：63 项自动化测试全部通过；幂等 reindex 重复执行后点位数不变。

## 技术栈

Python 3.13、FastAPI、Qdrant、BM25（jieba / rank_bm25）、Ollama、DeepSeek API、SQLite、PyMuPDF、Docker。

## 可展开讲的技术点

1. RRF 融合：用 `1/(k+rank)` 合并两路排名，规避分数量纲不一致。
2. 幂等入库：`uuid5(doc_id, chunk_index, content_hash)` 保证重复 reindex 不产生重复点。
3. 降级链：DeepSeek 失败重试后切 Ollama，响应带 `model_used` / `fallback_used`。
4. 引用校验：JSON Schema 枚举 + 数字核对 + 价格/送达证据守卫。
5. 评测驱动：Recall / MRR / nDCG + citation / abstention，五组模式对比。

> 说明：指标来自本机评测报告 `eval/reports/report-20261208.md`；bge-m3 尚未拉取时用 `qwen3-embedding:0.6b` 代替，换模型后需要重新 reindex 并重跑评测。
