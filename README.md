# SmartDocs AI

把文本型 PDF 保存到本机文档库，用关键词、字符相似度或语义检索定位片段，让本机 Ollama 根据片段回答问题。回答附带文件名和 PDF 页码，可直接展开对应原文；也可以选择「全部文档」跨文档检索。

## 生产级 RAG 升级（Stage 0–4）

在原「本机 Ollama + SQLite + 三选一检索」的基础上，增加了 Qdrant 向量库、BM25、RRF 融合、可插拔重排和 DeepSeek 主问答（Ollama 降级）。旧接口和旧检索模式保持可用，升级通过开关切换。

技术栈：Python 3.13 · FastAPI · Qdrant 1.20.3 · BM25（jieba + rank_bm25）· 本机 Ollama（嵌入/降级）· DeepSeek API（主问答）· SQLite · PyMuPDF。

```mermaid
flowchart TD
    UI[浏览器 / API] --> API[FastAPI<br/>旧接口保留]
    API --> H[GET /health<br/>Qdrant / Ollama / DeepSeek]
    API --> UP[入库<br/>PyMuPDF → 切片 500/80]
    UP --> EMB[嵌入<br/>bge-m3 / qwen3-embedding]
    EMB --> Q[(Qdrant<br/>smartdocs_chunks_v1)]
    EMB --> DB[(SQLite 元数据)]
    API --> RET[检索]
    RET --> BM[BM25 top-30]
    RET --> DE[Qdrant dense top-30]
    BM --> RRF[RRF 融合]
    DE --> RRF
    RRF --> RR[可插拔重排<br/>llm / cross-encoder / none]
    RR --> ANS[DeepSeek 主问答<br/>JSON Schema]
    ANS -->|失败重试 1 次| ANS
    ANS -->|仍失败| OLL[Ollama 降级]
    OLL --> OUT[回答 + 引用校验]
    ANS --> OUT
```

新增模块（开关切换，`legacy` 始终可用）：

| 模块 | 作用 |
| --- | --- |
| `app/config.py` | 集中环境变量配置，支持 `.env` |
| `app/health.py` | `/health` 依赖健康检查 |
| `app/rag/chunking.py` | 按页切片 500/80，稳定 `chunk_index` |
| `app/rag/embedding.py` | Ollama 批量嵌入 + 维度校验 |
| `app/rag/vector_store.py` | Qdrant 集合/alias/幂等 upsert/dense 检索 |
| `app/rag/bm25.py` | jieba + rank_bm25，回退字符 bigram |
| `app/rag/hybrid.py` | RRF 融合 |
| `app/rag/rerank.py` | `none / llm / cross-encoder` 可插拔重排 |
| `app/rag/answer.py` | DeepSeek 主 + Ollama 降级 + 引用校验 |
| `scripts/reindex.py` | SQLite → Qdrant 幂等重建 |
| `scripts/compare_retrieval.py` | 四模式检索对比 |
| `scripts/verify_answer.py` | 四条问答路径真实 HTTP 验收 |
| `eval/` | 44 例评测集与 5 组指标报告 |

新增 HTTP 接口（旧接口不变）：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | Qdrant / Ollama / DeepSeek 依赖状态 |
| POST | `/v2/search` | 混合检索（BM25 + dense + RRF + 重排），返回片段与分数 |
| POST | `/v2/answer` | 混合检索 + DeepSeek/Ollama 问答，返回 `answer`、`citations`、`matches`、`pages`、`model_used`、`fallback_used` |

工作台「检索设置」里新增「升级检索」开关：勾选后问题改走 `/v2/answer`（检索全部文档），状态栏会显示所用模型与是否降级；不勾选时完全保持旧行为。

### 界面截图

![SmartDocs 工作台](docs/screenshot-workbench.png)

左侧是文档库（含「全部文档」跨文档检索），右侧是提问区；展开「检索设置」可以看到「升级检索」开关。

### 快速开始（原生）

```powershell
# 1) 启动 Qdrant（数据在 workspace_files/data/qdrant）
scripts\start_qdrant.cmd

# 2) 把演示 PDF 入库后重建索引（首次需要向量）
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
python scripts\reindex.py

# 3) 启动服务，查看依赖状态
run_demo.cmd
# 浏览器打开 http://127.0.0.1:8002/health

# 4) 四种检索模式对比
python scripts\compare_retrieval.py --query "退货期限是多少？"
```

DeepSeek 密钥只从环境变量读取。需要主问答时，先点源脚本导出密钥，再启动服务或验收：

```powershell
Set-ExecutionPolicy -Scope Process Bypass
. .\scripts\run_dev.ps1
python scripts\verify_answer.py
```

### Docker（本机没有 Docker，compose 仅静态校验）

```bash
docker compose up --build
```

- `qdrant` 与 `app` 两个服务；Ollama 在宿主机（`host.docker.internal:11434`），Linux 用 `host-gateway`。
- 本机没有 Docker / WSL / Podman，也没有其它机器，因此 `Dockerfile` 与 `docker-compose.yml` 未实际构建验证；已加 `test_docker_config.py` 6 项静态校验（文件结构、端口、服务依赖、卷），防止配置漂移，运行时验证仍需在有 Docker 的环境完成。

### 评测指标（2026-12-09，44 例）

完整报告见 `eval/reports/report-20261209.md`。嵌入用 `bge-m3`（1024 维），重排与作答用本机 `qwen2.5:1.5b`。

| 模式 | Recall@5 | Recall@10 | MRR | nDCG@5 |
| --- | ---: | ---: | ---: | ---: |
| legacy（字符二元组） | 0.829 | 0.829 | 0.814 | 0.818 |
| dense（Qdrant） | 1.000 | 1.000 | 0.971 | 0.979 |
| bm25（jieba） | 0.171 | 0.171 | 0.171 | 0.171 |
| hybrid（RRF） | 1.000 | 1.000 | 0.971 | 0.979 |
| hybrid+rerank（1.5B） | 1.000 | 1.000 | 0.933 | 0.952 |

按语言（hybrid 模式）：

| 语言 | 用例 | Recall@5 | Recall@10 | MRR | nDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| en | 7 | 1.000 | 1.000 | 1.000 | 1.000 |
| zh | 28 | 1.000 | 1.000 | 0.964 | 0.974 |

答案指标：citation precision 1.000、recall 0.971、exact-match 0.943、answer term pass 0.857、abstention accuracy 0.667、P95 延迟 1.025 s（只统计答案生成）。英文 7 例的答案指标均为 1.000；中文 28 例 precision 1.000、exact 0.929。1.5B 作答本身有波动，数字以最新报告为准。

### 限制与成本

- `bge-m3` 已拉取（约 1.2 GB，1024 维），嵌入已切到 bge-m3；换嵌入模型后必须重新 reindex，旧向量不能混用。
- 在本评测集上 bge-m3 的 dense/hybrid MRR（0.971）略低于 `qwen3-embedding:0.6b`（0.986），差异来自小样本；重排接 1.5B 后 MRR 降到 0.898，配置 DeepSeek 后应用 `--answers` 重跑对比。
- 引用数字核对 + 价格/送达守卫 + 引用修复 + 索引页过滤把 citation exact-match 提到 0.943、precision 1.000；弃答准确率 0.667（1.5B 有波动），剩余 2 个不可回答用例（主板/加急报价）仍会被误答。
- 延迟（本机、4 片段）：`/v2/search` 关闭重排约 **0.06 s**、开启 LLM 重排约 **1.8 s**；作答约 **0.9 s**。旧接口未改动，速度不变。
- 慢的主因不是检索，而是默认开启的 LLM 重排；想更快可设 `SMARTDOCS_RERANK_MODE=none`。

### 评测说明

- 评测集：`eval/dataset.json`，44 例（35 可回答、9 不可回答；36 中文、8 英文），由 `eval/build_dataset.py` 生成。
- 覆盖：旧版 25 例 + 多文档、跨语言、不可回答、干扰页、表格、双栏版面。
- 一键重跑：`python eval/evaluate_rag.py --answers`，报告写到 `eval/reports/report-YYYYMMDD.{md,json}`。
- 指标含义：Recall@k 看前 k 条是否覆盖应引用的页；MRR 看第一条正确结果的位置；nDCG@5 兼顾位置和数量；citation 指标只统计可回答用例，abstention 只统计不可回答用例。
- `eval/reports/report-20261209.md` 里还有「按语言」和逐用例明细；`test_eval_dataset.py` 会校验评测集 id 唯一、页码不越界、字段一致。
- DeepSeek 只用于主问答/重排，费用低；Qdrant 与 Ollama 本地免费。密钥只从环境变量读取，`.env` 已在 `.gitignore`。

## 本机启动

在 Windows PowerShell 中进入项目根目录。项目已在 Python 3.13.9 上验证，运行依赖及版本见 `requirements.txt`。已有可用的 `.venv` 时可以跳过环境准备。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

如果 `py -3.13` 找不到解释器，可以用已安装的 Python 3.13 完整路径创建环境，再运行上面的依赖安装命令。例如本机的 Python 位于 `D:\DevTools\Python313\python.exe` 时，可运行 `& "D:\DevTools\Python313\python.exe" -m venv .venv`。

启动本机 Ollama，准备问答模型 `qwen2.5:1.5b` 和语义检索模型 `qwen3-embedding:0.6b`。已经下载过的模型可以跳过拉取。若当前终端找不到 `ollama`，可使用安装目录下的 `ollama.exe`。

```powershell
ollama pull qwen2.5:1.5b
ollama pull qwen3-embedding:0.6b
```

从项目根目录运行演示脚本。脚本配置本机模型并在 8002 端口启动服务。若换用其他模型服务，其 Chat Completions 接口需要支持 `response_format: json_schema`。

```powershell
.\run_demo.cmd
```

脚本会先显示本机 Ollama 的连接和模型状态，再打印工作台地址。模型尚未就绪时仍可上传和管理文档。需要换端口时，可运行 `.\run_demo.cmd 8003`。

## 浏览器演示

打开 [文档问答工作台](http://127.0.0.1:8002/app)，上传文本型 PDF，选中文档后直接输入问题。默认使用语义检索，在「检索设置」里可以切换模式。答案下面可展开本次命中的检索片段，点击引用页码则会定位到该页完整的提取文本。工作台和 [API 文档](http://127.0.0.1:8002/docs) 使用同一个本机文档库。

文档库可以按文件名的一部分筛选。用「刷新」可以同步其他标签页或 API 中的文档变更，当前文档仍存在时会保留选中状态和回答。左侧列表顶部的「全部文档」会跨所有已入库文档检索，回答里的引用会带文件名，点开后同样能核对引用页全文。

### 工作台人工验收

先运行 `.\run_demo.cmd`，打开 http://127.0.0.1:8002/app。`workspace_files/output/` 里应当已有 `demo.pdf` 和 `smartdocs-semantic-demo.pdf`；没有的话，先运行本节末尾的生成命令。逐项核对下表，「预期」一栏不符就记下来。

| # | 操作 | 预期 |
|---|---|---|
| 1 | 首次打开页面 | 文档库显示「N 份」，已保存的文档列在左侧 |
| 2 | 上传 `demo.pdf` | 提示「已保存。」，左侧出现该文档并被选中 |
| 3 | 再次上传同一个 `demo.pdf` | 提示「文档已在库中。」，列表仍只有一条 |
| 4 | 选择扩展名不是 `.pdf` 的文件 | 提示「请选择 PDF 文件。」，上传按钮不可用 |
| 5 | 选中 `demo.pdf`，问 `How many days do customers have to request a refund?` | 回答 14 days，右侧出现「第 2 页」 |
| 6 | 点「第 2 页」 | 「引用页全文」展开第 2 页，能读到 14 天的原文 |
| 7 | 在问题框按 **Ctrl+Enter** | 提交提问；普通 Enter 只换行，不提交 |
| 8 | 回答生成期间在输入框写下一题 | 输入框可编辑；回答完成后草稿仍在，回答区标明已提交的原问题 |
| 9 | 点「复制答案」，粘贴到记事本 | 内容含答案、文件名和引用页码 |
| 10 | 选 `smartdocs-semantic-demo.pdf`，问「客服电话是多少？」 | 提示未检索到可用片段，无引用页码，「引用页全文」区域隐藏 |
| 11 | 在「按文件名筛选」输入不存在的名字 | 提示「没有匹配的文件名。」，清空后恢复列表 |
| 12 | 删除所选文档并确认 | 提示「已删除。」，自动选中筛选结果里的第一份；库空时清除选择 |
| 13 | 开发者工具切到 390 px 宽 | 页面没有横向滚动条 |
| 14 | 选中列表顶部的「全部文档」，问 `How long do refunds take?` | 上方显示「全部文档（2 份）」，回答 14 days，引用显示 `demo.pdf · 第 2 页` |
| 15 | 展开「检索设置」，勾选「升级检索」，问「退货期限是多少？」 | 回答「7天内寄回」，引用 `smartdocs-semantic-demo.pdf · 第 2 页`，状态栏显示所用模型；取消勾选后回到旧检索 |

第 15 项需要先启动 Qdrant（`scripts\start_qdrant.cmd`）并用 bge-m3 跑过 `python scripts\reindex.py`；否则 `/v2` 会退化为 BM25-only。该项已于 2026-12-09 人工验证通过：勾选「升级检索」后问「退货期限是多少？」，回答「退货期限是7天」，引用只有 `smartdocs-semantic-demo.pdf · 第 2 页`。

剪贴板受限或窗口过窄时，第 9、13 项可以跳过，跳过哪些在记录里注明即可。

用以下命令在项目的 `workspace_files/output/` 中生成两份两页 PDF。语义检索样例的第 1 页是索引标题，第 2 页是实际退货规则。

```powershell
@'
from pathlib import Path

import pymupdf

output = Path("workspace_files/output")
output.mkdir(parents=True, exist_ok=True)
samples = [
    (
        "demo.pdf",
        ("Shipping takes 3 business days.", "Refunds are available within 14 days of purchase."),
        "helv",
    ),
    (
        "smartdocs-semantic-demo.pdf",
        (
            "\u9000\u8d27\u671f\u9650\u53ea\u662f\u7d22\u5f15\u6807\u9898\u3002",
            "\u5546\u54c1\u53ef\u5728\u7b7e\u6536\u540e\u4e03\u5929\u5185\u5bc4\u56de\u3002",
        ),
        "china-s",
    ),
]
for filename, pages, font in samples:
    with pymupdf.open() as pdf:
        for text in pages:
            pdf.new_page().insert_text((30, 30), text, fontname=font)
        pdf.save(output / filename)
'@ | .\.venv\Scripts\python.exe -B -
```

打开 [本机 API 文档](http://127.0.0.1:8002/docs)，展开 `POST /documents`，点 **Try it out**，上传 `smartdocs-semantic-demo.pdf`。全程将 `vector_search` 保持为 `false`。

| 步骤 | `query` | `question` | `semantic_search` | 核对结果 |
|---|---|---|---|---|
| 关键词基线 | 退货期限 | 留空 | `false` | `matches` 命中第 1 页索引标题 |
| 语义问答 | 退货期限 | 退货期限是多少？ | `true` | `matches` 首项为第 2 页，回答「签收后七天内寄回」，`citations: [2]` |
| 无依据 | 留空 | 客服电话是多少？ | `true` | `matches` 和 `citations` 均为空，回答提示缺少可用片段 |

在 **Server response → Response body** 里先看 `matches`，确认正确页进入上下文，再对照 `answer` 与 `citations`。以下是英文样例的补充演示。上传 `demo.pdf` 并关闭 `vector_search` 和 `semantic_search`。

| `query` | `question` | 预期结果 |
|---|---|---|
| `Refunds` | How many days do customers have to request a refund? | 14 天，`citations: [2]` |
| `office` | What is the office address? | 未检索到可用片段，`citations: []` |
| `Refunds` | What is the office address? | 已命中退款片段，但依据不足，`citations: []` |

只看原文时可以留空 `question`。如果提示无法连接模型服务，先检查 Ollama 是否启动；如果提示模型未找到，核对模型名称和下载状态。服务超时返回 HTTP 504，可稍后重试。接口地址、鉴权和模型返回格式分别有对应提示。

如需按语义检索，先让本机 Ollama 提供 `qwen3-embedding:0.6b`，再将 `semantic_search` 设为 `true`。开启后优先使用语义模式，查询取 `query`，留空时取 `question`。`matches` 的 `score` 表示语义相似度，页码仍来自 PDF。Ollama 的嵌入接口在本机 `127.0.0.1:11434`。

语义模式只保留相似度至少为 0.5 的片段。这个门槛来自当前小样例，用于减少低相关检索结果，其他文档仍需核对。

对于能识别的中文送达时效问题，如果检索片段只有发货或寄出信息，接口会返回资料不足和空引用。该规则覆盖常见中文表述，其他问题仍由模型根据检索片段作答。

对于能识别的中文金额问题，接口要求回答和至少一个引用片段出现明确金额或免收费表述。这能过滤掉时长和「以订单页为准」之类的答复。报价是否对应所问项目，仍需对照原文核验。

当检索只命中两页各一条单句报价，且两句只有报价写法不同，接口会并列返回两页原文，提示资料不足以确定应采用哪一条。带年份或适用条件的报价由模型根据提问判断。

对「保修期内外更换电池分别多少钱？」这类明确比较两个保修条件的问句，接口会分别查找以对应条件开头、包含同一项目的报价句。只找到一项时，仍引用该项的原文，并说明另一项缺少明确报价。

回答里出现具体数字时，接口会核对引用页，中文数字和阿拉伯数字按同一个数比较，「七天内」与「7 天」视为一致，「两周」按 14 天比较。某一页自己写了别的数字、完全没有回答中的数字，而另一引用页与回答对得上，该页就不再计为引用；页面完全没有数字时，还要求它与回答有连续的相同两字或相同的英文单词。例如问配送时效、回答 3 个工作日时，只提到退款 14 天的页面和只讲客服地址的页面都不会被引用。检索结果 `matches` 保持不变；所有引用页都对不上时不做删减。

数字核对能识别阿拉伯数字、常见中文数字，以及「两周」这类周数写法和 `fourteen days` 这类英文数词，都按天数比较。月份不做换算（「半个月」在不同文档里可能是 14 天，也可能按 15 天算），遇到时按「无法判断」保留原引用。

中文提问时，提示会额外要求模型用中文作答，即使检索到的原文是英文。

## 数据流与测试

上传的 PDF 在内存中按页提取正文，再切成最多 500 字符、保留原页码的片段。同页相邻片段的切分窗口重叠 80 个字符，以便检索跨越切片边界的词组。检索后，接口把命中的片段和问题交给模型，并检查返回的引用页码是否在检索结果中。当前支持文本型 PDF，文件上限为 10 MiB。模型回答仍可对照 PDF 原文核验。

演示服务在独立进程逐页解析 PDF，以便 FastAPI 在提取期间继续响应其他请求。解析进程一次处理一份文档，首次上传会启动该进程。如果解析进程异常退出，受影响的上传会收到 HTTP 503，服务会重建进程池供下次上传使用。 [PyMuPDF 多进程说明](https://pymupdf.readthedocs.io/en/latest/recipes-multiprocessing.html)

只有图像或空白页的 PDF 无法提取正文，上传会返回 HTTP 422，并提示先做 OCR 或换用文本型 PDF。含正文的文档保留原始页码。单文档接口每次检索一份文档；全库接口会遍历全部文档、分别检索后合并排序。即时上传按需计算语义向量，文档库会缓存片段向量。

双栏或多栏 PDF 按原文的内容流顺序提取。多数排版工具逐栏写入，提取结果仍按栏连续；如果内容流逐行交错，左右栏的文字会被穿插，跨行的词组随之拆开。实测这种版面下关键词检索查不到跨行词组，字符相似度和语义检索仍能命中并作答。遇到时改用语义检索，或先把 PDF 转成单栏。

### 保存文档后再提问

通过 `/docs` 调用 `POST /library` 上传 PDF，成功时返回 HTTP 201 和 `document_id`。`GET /library` 可找回文档 ID。随后调用 `POST /library/{document_id}/query`，填写与即时问答相同的查询或问题字段。

文件名和内容都相同的重复上传会返回 HTTP 200 和已有的文档 ID。改名或修改内容会保存为新文档。升级前没有记录文件指纹的文档仍可正常使用，首次再次上传会登记指纹并生成新 ID。

工作台问答默认发送 `compact_response=true`，响应会保留命中片段与引用页全文，省去其余页和全部切片列表。精简比例取决于引用了几页：实测 120 页文档引用 5 页时，响应从 1.3 MB 降到 31 KB。直接调用接口时，该参数默认关闭。

SQLite 保存在 `workspace_files/data/library.sqlite3`，记录文件名、字节数及逐页提取的正文。需要独立测试数据库时可设置 `SMARTDOCS_DATABASE_PATH`。数据库保存正文，原始 PDF 仍由使用者保管。重启应用后，可以用相同 ID 继续查询。

已入库的文档首次使用语义检索时，会保存片段向量。之后只为查询生成向量；嵌入模型版本或切片内容变化时会重新生成。缓存主要减少长文档重复问答中的计算，也会占用数据库空间。

模型列表暂时不可用时，本次请求会重新生成片段向量，等版本信息恢复后再使用匹配的缓存。缓存损坏或向量维度不一致时，也会自动重建。

FastAPI 启动时分别创建语义嵌入和问答 HTTP 客户端，重复请求复用连接，关闭时统一释放。问答的鉴权信息随该次请求发送。

在 `/docs` 调用 `DELETE /library/{document_id}` 可以删除保存的正文及向量缓存。成功返回 HTTP 204，旧 ID 此后不可查询。需要再次问答时，可重新上传原 PDF 获得新 ID。

#### 全库问答

`POST /library/query` 在全部已入库文档中检索并回答，表单字段与单文档查询相同，但不需要文档 ID，也没有 `compact_response`。每条命中片段和引用都带 `document_id` 与 `filename`。

| 字段 | 说明 |
|---|---|
| `document_count` | 本次参与的文档数 |
| `matches` | 跨文档合并后的前 5 条片段，含 `filename`、`page` 和 `citation_key` |
| `answer` | 模型回答；引用内部用 `citation_key`（`d3p2` 表示文档 3 第 2 页）标注 |
| `citations` | 解析后的引用列表，每项含 `document_id`、`filename`、`page` |
| `pages` | 被引用页的全文，用于核对 |

实现上会逐份加载文档、分别检索，再合并排序取前 5 条。语义模式为每份文档复用各自的向量缓存，但每次查询仍按文档数发送嵌入请求，文档越多延迟越高。合并后的片段可能集中在同一份文档。保修期内外比较和跨页同句式报价冲突这两条依赖单文档页码的规则暂不启用；金额与送达证据检查、引用数字核对照常生效。

工作台选中「全部文档」时提交到该接口，引用按钮显示「文件名 · 第 N 页」，复制答案会把同一文件的页码合并成一组。

#### 文档库完整演示

用独立数据库演示删除，便于保留平时使用的文档库。在项目根目录运行以下命令，再打开 [独立演示接口](http://127.0.0.1:8003/docs)。

```powershell
$demoRunId = [Guid]::NewGuid().ToString("N")
$env:SMARTDOCS_DATABASE_PATH = Join-Path (Get-Location).Path "workspace_files\tmp\library-demo-$demoRunId.sqlite3"
.\run_demo.cmd 8003
```

| 步骤 | 操作 | 核对结果 |
|---|---|---|
| 入库 | 用 `POST /library` 上传 `workspace_files/output/smartdocs-semantic-demo.pdf` | HTTP 201，记下 `document_id` |
| 重启 | 在同一个终端按 Ctrl+C，再运行 `.\run_demo.cmd 8003`，刷新 `/docs` 后调用 `GET /library` | 列表中仍有刚才的文件和 ID |
| 问答 | 调用 `POST /library/{document_id}/query`。填原 ID，`query` 填「退货期限」，`question` 填「退货期限是多少？」，开启 `semantic_search` | 答案提到七天，`matches` 首项来自第 2 页，`citations: [2]` |
| 删除 | 用 `DELETE /library/{document_id}` 删除刚上传的演示文档 | HTTP 204，刷新列表后该条目消失 |
| 复验 | 用旧 ID 再调用查询接口 | HTTP 404 |

展示时可以解释两个原理。SQLite 把逐页正文保存在磁盘上，因此重启后仍能向同一个 ID 提问。首次语义查询会生成并缓存向量，删除文档时 SQLite 将正文和该文档的向量记录一并清理。

### 一个可复述的排查案例

在多页退货样例里，先翻原文确定答案在第 2 页，再看 `matches`。关键词命中第 1 页索引，因为这一页出现了「退货期限」。第 2 页用「七天内寄回」表达同一规则，未进入模型上下文。接入本机嵌入模型后，用同一 PDF、同一查询复测，第 2 页升到首位，并在浏览器验证了答案和引用。

另一个实际失败是语义检索把低相关的退货片段交给模型，导致客服号码问题误答「七天」。加入 0.5 相似度门槛后，同一请求返回空检索和空引用。已验证的小样例不能代表所有文档，仍需核对引用页是否真正支撑回答。

### 技术决策与取舍

这些选择都不是唯一解，记录理由和代价，便于复述和复盘。

**保留字符向量检索。** 它按相邻两字频次算相似度，不依赖嵌入模型，在 Ollama 语义模型不可用时仍能检索。代价是精度低，长文档里容易把弱相关片段排进前列。实测双栏交错版面下关键词会失效，字符相似度反而仍能命中，这也是它作为兜底的依据之一。

**用数字核对纠正引用，而不是让模型自查。** 提示词里要求「只引用直接支持的页」实测无效，要求逐字引文还让两项回归失败。数字是可验证的客观锚点，跨语言可比，「七」「7」「fourteen days」都能换算成同一个数，而且可以设计成「无法证明就不删」。代价是只覆盖含数字的回答，月份这类换算被刻意跳过。

**不引入版面重排模型。** 多数双栏 PDF 的内容流逐栏写入，现有提取顺序正确；改成按坐标排序反而会让这些文档逐行交错。真正的阅读顺序重建需要列检测，投入和依赖都超出示例项目范围，所以选择记录限制并用语义检索兜底。

**JSON Schema 约束加应用侧二次校验。** 只在提示词里要求格式不可靠。Schema 在模型服务端限制结构和允许页码，应用侧仍独立校验，防止服务忽略该参数。代价是要求模型服务支持 `response_format`。

**PDF 放独立进程解析。** 解析是 CPU 密集操作，可能因坏文件崩溃。放在进程池里可以避免阻塞事件循环，崩溃时返回 503 并重建进程池。代价是多进程带来的日志句柄和残留进程问题，已写进故障排查表。

**向量缓存的键包含模型摘要和切片摘要。** 模型同名更新或切片内容变化时缓存自动失效；取不到版本信息时跳过缓存而不是报错，保证功能可用。

**不引入前端框架和独立向量数据库。** 工作台只有一个页面，原生 JavaScript 加一次 `fetch` 就够，省掉构建步骤和依赖。片段向量直接存进 SQLite 的文本列，几千个片段的规模下缓存和读取都能应付；文档量或并发上来之后再考虑专用向量库。

### 常见故障排查

| 现象 | 可能原因 | 处理 |
|---|---|---|
| 工作台打不开，或提示「请求未能完成」 | 本地服务没有启动 | 在项目根目录运行 `.\run_demo.cmd` |
| 启动时报端口被占用 | 8002 已被其他进程使用 | 换端口 `.\run_demo.cmd 8003`，或结束占用 8002 的进程 |
| 启动时报「文件正由另一进程使用」 | 上次强制结束服务，PDF 解析子进程残留并占着日志 | 结束残留的 `multiprocessing.spawn` python 进程后再启动；正常按 Ctrl+C 关闭不会出现 |
| 改了代码但页面行为没变 | 演示服务还是改动前启动的旧进程 | 重启 `run_demo.cmd` |
| 提示无法连接模型服务（503） | Ollama 没有启动 | 启动 Ollama 后重试 |
| 提示模型未找到（503） | 模型名不对或尚未下载 | `ollama list` 核对名称，必要时 `ollama pull` |
| 提示服务响应超时（504） | 模型正忙，或文档过长 | 稍后重试；也可以先缩短文档或换更小的模型 |
| 上传返回 422 | PDF 里没有可提取的文字（扫描件） | 先做 OCR，或换文本型 PDF |
| 上传返回 413 | 文件超过 10 MiB | 压缩或拆分 PDF |
| 上传返回 400 | 不是 PDF、文件损坏或需要密码 | 换文件；加密文档先去密码 |
| 问答返回 502「内容格式无效」 | 模型服务不支持 `response_format: json_schema` | 换支持该参数的服务，或改用本机 Ollama |
| 文档列表和刚上传的不一致 | 其他标签页或 API 改过文档库 | 点「刷新」同步 |
| API 文档页面一片空白 | `/docs` 的 Swagger UI 从 jsdelivr CDN 加载，离线时取不到脚本 | 联网后再打开；或直接访问 `/openapi.json` 查看接口定义，本机服务和问答不受影响 |

### 90 秒面试演示

1. **展示结果。** 在工作台上传 `demo.pdf`，问 `How many days do customers have to request a refund?`。点回答旁的「第 2 页」，对照原文确认 14 天。这是学习者实际验收过的场景。
2. **解释一次改进。** 切到中文退货样例，关键词填「退货期限」，问题填「退货期限是多少？」。先演示关键词模式只找到第 1 页索引，再只切换到语义模式。确认第 2 页排在首位，回答是签收后七天内可以寄回。
3. **展示能力边界。** 保持语义模式，清空关键词，问「客服电话是多少？」。原文没有提供电话，界面提示未检索到可用片段，也没有引用页码。

**一句话讲清数据流。** FastAPI 接收 PDF，PyMuPDF 按页提取文本并切成重叠片段，SQLite 保存正文和片段向量。本机 Ollama 根据检索到的片段回答，工作台用返回的页码打开对应页。

**说清自己的工作。** 用自己实际参与的步骤来讲。例如先从 PDF 确定预期页码，再提问并亲手核对第 2 页；遇到问题时，把请求和响应交给 AI 协作排查，最后复验。可以用中文样例解释为什么原文明明有答案，关键词模式却找不到它。

**可引用的测试数据。** 第一版交付时 15 项回归通过，现已扩展到 36 项；25 个专项样例里 3B 通过 25/25，1.5B 通过 24/25，剩下 1 例标注为已知问题。同一台机器上，50 片段文档的热查询中位数约 0.63 秒，首次查询约 2.8 秒（含全部片段嵌入），测量只包含检索。更早的对照显示，复用 HTTP 客户端把同一场景从约 1.06 秒降到约 0.54 秒；2026-11-30 三次复测为 0.62、0.64、0.63 秒，差异属机器负载波动。详细条件和失败案例见 [进度记录](PROGRESS.md)。

## 测试与自检

Ollama 服务启动后，可在项目根目录运行回归测试。HTTPX 的 ASGI 测试传输会在进程内把请求交给 FastAPI，不需要先启动 Uvicorn。涉及模型的用例会访问本机 Ollama。

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v test_document_qa
```

升级后的检索、问答和评测集另有测试，连同 `test_document_qa` 共 **77 项**：

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest test_document_qa test_rag_retrieval test_rag_answer test_eval_dataset test_docker_config
```

`test_rag_retrieval` 用 Qdrant `:memory:` 与确定性向量，`test_rag_answer` 用假 HTTP 客户端，两者都不依赖 Qdrant 服务端或 Ollama；`test_docker_config` 只做 Docker 文件的静态校验。

测试的临时数据库默认放在 `workspace_files/tmp/`。如果这个目录没有写权限，可以先设置 `$env:SMARTDOCS_TEST_TMP` 指向一个可写目录，再运行测试；测试结束后该目录下的临时库会自动清理。

交付前可以一条命令跑完全部自检：检查本机模型、运行回归测试，再依次评估两种问答模型，最后输出汇总，失败时退出码为 1。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 check.py
```

本机没装的问答模型会被跳过并在汇总里说明。只需评估部分模型时加 `--models`，例如 `--models qwen2.5:1.5b`。加 `--demo` 会把冷启动演示复测也纳入同一条命令，覆盖回归、评估和端到端三层。

`demo_check.py` 用临时数据库和一个随机空闲端口起一个独立服务，按演示顺序复测一遍：上传两份样例、三种问法、精简响应和删除，跑完自动关闭，不影响 8002 上正在运行的演示服务。需要固定端口时加 `--port 8004`。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 demo_check.py
```

`benchmarks/` 里有两个基准脚本，用来复现前面引用的延迟和响应体积数据，用法见 [benchmarks/README.md](benchmarks/README.md)。

下列评估另外检查多页引用、资料不足，以及同页多个项目和不同条件的报价。样例覆盖两页短文档、六页长文档和中英混合文档。它会打印每例的实际回答和页码，存在失败时退出码为 1。可用 `--model` 对比已经导入 Ollama 的问答模型。

样例默认使用语义模式。关注关键词和字符向量模式的样例会在用例里单独指定查询词和模式，因此这两条检索路径也有评估覆盖。输出里的 `[semantic]`、`[keyword]`、`[vector]` 标出每例实际使用的模式。

最后一条 `library_round_trip` 走的是文档库入口：入库、按 ID 问答、精简响应、删除后按旧 ID 查询应返回 404。它使用临时数据库，不会写入 `workspace_files/data/` 里的演示库。

`two_column_interleaved` 用一份逐行交错的双栏 PDF 验证兜底能力：关键词模式在这种版面上查不到跨行词组，字符相似度和语义模式仍应引用第 1 页并答出「七天」。

确认是已知问题、暂时不修的样例可以写 `xfail` 说明原因。它失败时记为 `XFAIL` 且不影响退出码，通过时记为 `XPASS`，提示这个问题可能已经修复。当前有 1 例标注：1.5B 无法把中文「专业版」对应到英文表格里的 `Pro plan`，3B 可以。

完整评估用 `--model` 指定问答模型：

```powershell
.\.venv\Scripts\python.exe -B evaluate_document_qa.py --model qwen2.5:1.5b
```

只想跑某一条时用 `--only` 加样例名。接口返回 HTML 或错误状态时，该例记为 FAIL 并打印状态码，不会中断整轮评估。

```powershell
.\.venv\Scripts\python.exe -B evaluate_document_qa.py --only vector_shipping_excludes_refund_page
```

本机内存有限时，先跑 3B 评估再跑回归会让 Ollama 反复换入换出模型，同样 36 项测试可能从 10 秒变成几十秒，极端时到 20 分钟。两条命令分开执行，或等 3B 模型卸载后再跑回归。
