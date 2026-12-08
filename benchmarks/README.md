# 基准脚本

用于复现 README 引用的性能数据。两个脚本都通过 HTTPX 的 ASGI 传输在进程内调用 FastAPI，不需要先启动 Uvicorn，但需要本机 Ollama 和 `qwen3-embedding:0.6b`。每次运行都会用临时数据库，不会写入 `workspace_files/data/`。

## 语义检索耗时

```powershell
.\.venv\Scripts\python.exe -B -X utf8 benchmarks\bench_retrieval.py
```

生成一份 50 片段的单页 PDF，先做一次冷查询（嵌入全部片段），再重复热查询并打印中位数。只测检索：`question` 留空，不调用问答模型。可加 `--runs` 改热查询次数。

2026-11-30 本机多次运行的热查询中位数在 0.62～0.69 秒之间，首次查询约 2.8 秒。数值受同时运行的演示服务和已加载模型影响。

## 精简响应体积

```powershell
.\.venv\Scripts\python.exe -B -X utf8 benchmarks\bench_compact_response.py
```

生成 120 页文档并做一次语义问答，对比 `compact_response` 开关前后的响应字节数。可加 `--pages` 改页数。

压缩比取决于引用了几页，不是固定值。2026-11-30 实测 120 页、480 片段：完整响应 1,299,725 字节，精简响应 31,457 字节，减少 97.58%，引用 5 页。只引用 1 页的短样例曾得到 99.47%。
