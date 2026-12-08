"""可插拔重排：none / llm / cross-encoder。

- ``none``：原样返回，保证检索链路默认可用；
- ``llm``：Stage 2 接入 DeepSeek 后真正重排，当前安全退化为不重排；
- ``cross-encoder``：依赖额外模型，按需实现。
"""


def rerank(query, candidates, *, mode="none", **options):
    """按 ``mode`` 重排候选；未配置的能力不会让调用方崩溃。"""
    if mode in (None, "", "none"):
        return list(candidates)
    if mode == "llm":
        return _rerank_llm(query, candidates, **options)
    if mode == "cross-encoder":
        raise NotImplementedError("cross-encoder 重排尚未接入")
    raise ValueError(f"未知的 rerank 模式: {mode}")


def _rerank_llm(query, candidates, **options):
    # Stage 2 再接入 DeepSeek；在那之前用“不重排”作为安全默认。
    return list(candidates)
