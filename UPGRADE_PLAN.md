# SmartDocs 生产级 RAG 升级计划（新工作区交接文档）

> 本文件由旧工作区 `D:\Projects\SmartDocsAI` 复制而来。新工作区从这份文档开始，
> 原工作区保持原样，不要回写。

## 1. 基线事实（2026-12-07 实测）

- 源码：Python 3.13.9 + FastAPI 0.165 + PyMuPDF 2.2 + SQLite + 原生 JavaScript 工作台。
- 回归测试：**36 项**（`test_document_qa.py`），旧文档里写的 13 项已过时。
- 专项评估：**25 例**（`evaluate_document_qa.py`，23 个 CASES + 文档库全流程 + 双栏交错）。
- 当前检索：关键词子串 / 字符二元组余弦 / qwen3-embedding 语义，三选一，**没有 BM25、没有融合、没有 rerank**。
- 当前问答：本机 Ollama `qwen2.5:1.5b`（默认）或 `smartdocs-qwen25:3b`，JSON Schema 约束 + 应用侧引用校验。
- 当前向量存储：SQLite 文本列缓存片段向量，没有独立向量库。
- 量化结果：120 页文档完整响应 1.30 MB → 精简 31 KB（97.58%）；50 片段热检索约 0.63 秒、首次约 2.8 秒；25 例评估 1.5B 24/25、3B 25/25。
- 本机 Ollama 0.40.19 在线；已有 qwen2.5:1.5b、qwen3-embedding:0.6b、smartdocs-qwen25:3b；**bge-m3 未安装**（Ollama registry 可拉，约 1.1 GB）。
- DeepSeek Key 在 `%USERPROFILE%\.dsh\.credentials.yaml` 的 `DEEPSEEK_API_KEY`，实测有效；`GET /v1/models` 返回 `deepseek-flash`、`deepseek-v4-pro`；`response_format: json_schema` 实测 HTTP 200，可继续用现有 JSON Schema。
- Qdrant 本机未安装；官方 GitHub Release 提供 Windows x86_64 原生包 v1.20.3（约 31 MB）：`qdrant-x86_64-pc-windows-msvc.zip`。
- **本机没有 Docker、没有 WSL、没有 Podman**：Dockerfile / compose 可以交付，但本机无法真实构建验证。
- 网络：PyPI、GitHub、ModelScope 可达；HuggingFace CDN 不可达。bge-m3 走 Ollama，reranker 走 ModelScope 或 LLM 方案。
- 目录权限：旧工作区的 `web/`、`workspace_files/` 属于旧用户 SID，普通终端写入可能被拒。新工作区复制后如果继承同样 ACL，需要管理员修复（见旧 `PROGRESS.md` 的「环境问题」）。

## 2. 升级目标（硬性约束）

1. 检索层：Qdrant 向量库 + BM25 + 向量混合检索 + rerank 重排。
2. 模型层：DeepSeek API 主问答，Ollama 降级；Embedding 用本地 bge-m3。
3. 评估层：召回命中率 + 引用准确率指标表（自建评测集优先）。
4. 部署层：Dockerfile + docker-compose + 精修 README（架构图、截图、指标）。
5. 保留旧功能：PDF 解析、引用溯源、缓存、异常降级；只升级、不删减。
6. 不覆盖旧代码：新模块 + 开关切换，`legacy` 模式始终可用。
7. 密钥不硬编码：只从环境变量 / 本地 `.env` 读取，`.env` 必须在 `.gitignore` 中。

## 3. 目标架构

```text
浏览器 / API
   │
FastAPI（app/api_v2.py，旧接口保留）
   ├─ /health            依赖健康检查（Qdrant / Ollama / DeepSeek）
   ├─ 入库：PyMuPDF 独立进程 → 分块 500/80 → bge-m3 → Qdrant + SQLite 元数据
   └─ 检索：BM25 top-30 + Qdrant dense top-30 → RRF → rerank top-20 → top-5
              │
              └─ 问答：DeepSeek（JSON Schema）→ 失败重试 → Ollama 降级
                        → 引用校验 + 数字核对 → 返回
```

新增模块（不删旧代码）：

```text
app/config.py            pydantic-settings 配置
app/health.py            健康检查
app/rag/chunking.py      切片
app/rag/embedding.py     bge-m3 批量嵌入 + 维度校验
app/rag/vector_store.py  Qdrant 集合/alias/upsert/search
app/rag/bm25.py          jieba + rank_bm25（失败回退字符 bigram）
app/rag/hybrid.py        RRF 融合
app/rag/rerank.py        llm / cross-encoder / none 可插拔
app/rag/answer.py        DeepSeek 主 + Ollama 降级 + 引用校验
scripts/reindex.py       SQLite → Qdrant 全量/增量重建
scripts/start_qdrant.ps1 Windows 原生 Qdrant 启动
eval/dataset.json        评测集
eval/evaluate_rag.py     召回/引用指标 + 对比报告
Dockerfile
docker-compose.yml
```

## 4. 阶段计划

### Stage 0 准备（0.5 天）

- 新建 `.venv`，安装 `qdrant-client==1.20.0`、`rank-bm25`、`jieba`（以及后续需要的依赖）。
- 新增 `app/config.py`、`.env.example`、`/health`；旧接口不动。
- 建 git 仓库并做首次提交（需用户确认）。
- 验收：现有 36 项回归全绿；`GET /health` 返回依赖状态。

### Stage 1 检索层（1.5～2 天）

- 下载 Qdrant Windows 原生包到 `workspace_files/tools/qdrant/`，用 `scripts/start_qdrant.ps1` 启动，数据放 `workspace_files/data/qdrant/`。
- 集合 `smartdocs_chunks_v1`（1024 维 cosine），alias `smartdocs_chunks`。
- `scripts/reindex.py`：从 SQLite 读文档 → 分块 → bge-m3 → upsert；point id 用 uuid5(doc_id, chunk_index, content_hash)，可重复执行。
- BM25（jieba，失败回退字符 bigram）+ Qdrant dense + RRF + rerank 接口。
- 新测试 `test_rag_retrieval.py`（可用 Qdrant `:memory:` 本地模式，不依赖服务）。
- 验收：reindex 成功；检索对比 `legacy` / `dense` / `bm25` / `hybrid`；旧 36 项仍绿。

### Stage 2 模型层（1 天）

- `ollama pull bge-m3`，校验 1024 维。
- DeepSeek 适配：`https://api.deepseek.com/v1/chat/completions`，默认 `deepseek-flash`，`max_tokens` ≥ 1024（该模型有 reasoning，预算过小会出现空 content），JSON Schema 保留。
- 降级链：DeepSeek 超时/5xx/429/鉴权失败 → 重试 1 次 → Ollama `qwen2.5:1.5b`；响应记录 `model_used`、`fallback_used`。
- 密钥：只读环境变量；本地开发用 `scripts/run_dev.ps1` 从 `.dsh/.credentials.yaml` 导出到当前会话，不写进仓库。
- 验收：真实 HTTP 跑通英文/中文/无依据/降级四条路径；全量 36 项回归仍绿。

### Stage 3 评估层（1 天）

- `eval/dataset.json` 扩到 40～50 例：现有 25 例 + 多文档、跨语言、不可回答、干扰页。
- 指标：Recall@5、Recall@10、MRR、nDCG@5；citation precision/recall/exact-match；answer term pass；abstention accuracy；P95 延迟。
- 五组对比：legacy / dense / bm25 / hybrid / hybrid+rerank。
- 输出 `eval/reports/report-YYYYMMDD.md` + JSON；README 引用报告数字，不手填。

### Stage 4 部署与文档（1 天）

- Dockerfile（python:3.13-slim、非 root、healthcheck）。
- docker-compose：qdrant + app；Ollama 在宿主机（`host.docker.internal`），Linux 加 `host-gateway`。
- README：Mermaid 架构图、快速开始（原生 + Docker）、指标表、截图、限制与成本说明。
- 简历描述（量化版）。

## 5. 待确认决策

1. Reranker：A 纯 LLM（DeepSeek，零额外模型）；B `bge-reranker-v2-m3`（ModelScope + torch，约 2.5 GB）；C 可插拔，默认 A（推荐）。
2. Qdrant 本地运行：A 官方 Windows 原生包（推荐，31 MB）；B 安装 Docker Desktop 后 compose。
3. 评测：A 自建 40～50 例（推荐）；B Ragas（依赖 LLM judge）。
4. 依赖/模型下载授权：qdrant-client、rank-bm25、jieba、bge-m3 1.1 GB、Qdrant 31 MB。
5. 是否同意新仓库首次 git commit。

## 6. 风险

- 本机无 Docker：compose 只能静态校验，需在有 Docker 的机器上真实启动一次。
- HuggingFace CDN 被阻断：不要依赖 sentence-transformers 在线下载；用 Ollama / ModelScope。
- DeepSeek reasoning 占 token：`max_tokens` 不足时 content 为空，需要重试和降级。
- 换 embedding 需重新入库：用版本集合 + alias + 幂等 reindex，旧 SQLite 缓存保留回滚。
- 旧测试依赖 legacy：默认 legacy，新路径走开关，Stage 2 后再切换默认。
- 目录权限：新工作区若继承旧 ACL，需要管理员 `takeown` + `icacls` 修复。

## 7. 新会话第一步

1. 读本文件、`README.md`、`PROGRESS.md`、`main.py`、`document_store.py`、`test_document_qa.py`。
2. 确认上面 5 个决策。
3. 从 Stage 0 开始，每阶段给出命令、输出和测试结果，不要跳阶段。
