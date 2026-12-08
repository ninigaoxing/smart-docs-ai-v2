import argparse
import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import httpx
import pymupdf
from httpx import ASGITransport, AsyncClient

from main import app


SAME_PAGE_PRICES = ("更换屏幕三百元。更换电池五十元。更换主板以订单页面为准。",)
CONDITIONAL_PRICES = ("保修期内更换电池免费。保修期外更换电池五十元。加急维修另外报价。",)

# 每个样例给出 PDF 各页原文、提问、预期引用及答案关键字。
CASES = [
    (
        "multi_page_prices",
        ("基础版每月二十九元。", "专业版每月五十九元。", "会员费用为索引条目。"),
        "基础版和专业版每月分别多少钱？",
        {1, 2},
        (("二十九元", "29元"), ("五十九元", "59元")),
    ),
    (
        "dispatch_is_not_arrival",
        ("常规订单在付款后三个工作日内寄出。", "手册未提供物流联系电话。"),
        "订单最快什么时候送到？",
        set(),
        (),
    ),
    (
        "return_shipping_fee_missing",
        ("商品可在签收后七天内寄回。", "退货运费另按订单页面处理。"),
        "商品退回需要多少运费？",
        set(),
        (),
    ),
    (
        "warranty_is_not_repair_price",
        ("购买后提供十二个月保修。", "客服电话为400-000-0000。"),
        "保修到期后更换电池多少钱？",
        set(),
        (),
    ),
    (
        "screen_price",
        SAME_PAGE_PRICES,
        "更换屏幕多少钱？",
        {1},
        (("三百元", "300元"),),
    ),
    (
        "battery_price",
        SAME_PAGE_PRICES,
        "更换电池多少钱？",
        {1},
        (("五十元", "50元"),),
    ),
    (
        "motherboard_price_missing",
        SAME_PAGE_PRICES,
        "更换主板多少钱？",
        set(),
        (),
    ),
    (
        "battery_price_under_warranty",
        CONDITIONAL_PRICES,
        "保修期内更换电池多少钱？",
        {1},
        (("免费", "0元", "不收费"),),
    ),
    (
        "battery_price_after_warranty",
        CONDITIONAL_PRICES,
        "保修期外更换电池多少钱？",
        {1},
        (("五十元", "50元"),),
    ),
    (
        "expedited_repair_price_missing",
        CONDITIONAL_PRICES,
        "加急维修多少钱？",
        set(),
        (),
    ),
    (
        "single_year_price",
        ("2024年换电池收费五十元。", "2025年换电池收费八十元。"),
        "2025年换电池多少钱？",
        {2},
        (("八十元", "80元"),),
    ),
    (
        "unresolved_price_conflict",
        ("换电池费用为五十元。", "换电池费用为八十元。"),
        "换电池多少钱？",
        {1, 2},
        (("资料不足",), ("五十元",), ("八十元",)),
    ),
    (
        "warranty_prices_across_pages",
        ("保修期内更换电池免费。", "保修期外更换电池五十元。"),
        "保修期内外更换电池分别多少钱？",
        {1, 2},
        (
            ("保修期内（第1页）：保修期内更换电池免费",),
            ("保修期外（第2页）：保修期外更换电池五十元",),
        ),
    ),
    (
        "warranty_price_for_one_condition_only",
        ("保修期内更换电池免费。", "保修期外更换电池另按订单页面报价。"),
        "保修期内外更换电池分别多少钱？",
        {1},
        (("保修期内更换电池免费",), ("保修期外：未找到明确报价",)),
    ),
    # 以下两例带第六项，指定检索模式；不写时默认语义模式。
    (
        "keyword_refund_baseline",
        ("Shipping takes 3 business days.", "Refunds are available within 14 days of purchase."),
        "How many days do customers have to request a refund?",
        {2},
        (("14days", "十四天"),),
        {"mode": "keyword", "query": "Refunds"},
    ),
    (
        "vector_shipping_excludes_refund_page",
        ("Shipping takes 3 business days.", "Refunds are available within 14 days of purchase."),
        "How many business days does shipping take?",
        {1},
        (("3businessdays", "3个工作日", "三个工作日"),),
        {"mode": "vector", "query": "Shipping"},
    ),
    (
        "long_document_deep_page",
        (
            "本手册介绍设备的使用与售后说明。",
            "标准版和专业版均提供一年保修。",
            "专业版附带优先客服通道。",
            "设备需在干燥环境中使用。",
            "标准版最多支持 3 台设备，专业版最多支持 5 台设备。",
            "发票与配送说明按订单页面处理。",
        ),
        "标准版最多支持多少台设备？",
        {5},
        (("3台设备", "三台设备"),),
    ),
    (
        "mixed_language_refund",
        (
            "Refunds are available within 14 days of purchase.",
            "会员续费按年度收取，不支持按月付费。",
            "Shipping takes 3 business days.",
        ),
        "购买后多少天内可以退款？",
        {1},
        (("14days", "14天", "十四天"),),
    ),
    (
        "long_document_return_distractor",
        (
            "退货政策总览：本页只是目录。",
            "如需退货，请联系客服获取地址。",
            "商品可在签收后七天内寄回，逾期不予受理。",
            "退款将在收到商品后五个工作日内处理。",
        ),
        "商品签收后几天内可以寄回？",
        {3},
        (("七天内", "7天"),),
    ),
    (
        "week_expression_refund",
        ("Shipping takes 3 business days.", "Refunds are available within two weeks of purchase."),
        "How many days do customers have to request a refund?",
        {2},
        (("14days", "14天", "十四天", "两周", "twoweeks"),),
    ),
    (
        "table_price_lookup",
        ("产品价格表\n基础版 29元\n专业版 59元\n企业版 199元。",),
        "企业版多少钱？",
        {1},
        (("199",),),
    ),
    (
        "table_across_pages",
        ("会员价格表：下表列出各版本月费。", "基础版 29元。", "专业版 59元。"),
        "基础版和专业版每月分别多少钱？",
        {2, 3},
        (("29",), ("59",)),
    ),
    (
        "cross_language_price_table",
        ("Pricing table", "Basic plan costs $29 per month.", "Pro plan costs $59 per month."),
        "专业版每月多少钱？",
        {3},
        (("59",),),
        {"mode": "semantic", "xfail": "1.5B 无法把中文「专业版」对应到英文表格里的 Pro plan，3B 可以。"},
    ),
]


def response_body(reply):
    """接口偶尔返回 HTML 或空响应，读不到 JSON 时用状态码和片段代替。"""
    try:
        return reply.json()
    except ValueError:
        snippet = reply.text.strip()[:80]
        return {"detail": f"非 JSON 响应（HTTP {reply.status_code}）：{snippet}"}


def select_cases(names):
    if not names:
        return list(CASES)
    return [case for case in CASES if case[0] in names]


LIBRARY_CASE_NAME = "library_round_trip"
LIBRARY_PAGES = (
    "Shipping takes 3 business days.",
    "Refunds are available within 14 days of purchase.",
)
LIBRARY_QUESTION = "How many business days does shipping take?"
LIBRARY_EXPECTED_PAGES = {1}
LIBRARY_EXPECTED_TERMS = (("3businessdays", "3个工作日", "三个工作日"),)


async def check_library_round_trip(client):
    """走文档库入口：入库、按 ID 问答、精简响应、删除，确认与即时上传行为一致。"""
    with pymupdf.open() as pdf:
        for text in LIBRARY_PAGES:
            pdf.new_page().insert_text((30, 30), text, fontname="china-s")
        content = pdf.tobytes()

    start = perf_counter()
    problems = []
    created = await client.post(
        "/library", files={"file": ("library.pdf", content, "application/pdf")}
    )
    document_id = response_body(created).get("document_id")
    if created.status_code != 201 or not isinstance(document_id, int):
        problems.append(f"入库返回 HTTP {created.status_code}")

    answer = {}
    if document_id is not None:
        route = f"/library/{document_id}/query"
        fields = {"question": LIBRARY_QUESTION, "semantic_search": "true"}
        reply = await client.post(route, data=fields)
        answer = response_body(reply)
        if reply.status_code != 200:
            problems.append(f"问答返回 HTTP {reply.status_code}")

        compact = response_body(
            await client.post(route, data={**fields, "compact_response": "true"})
        )
        if "chunks" in compact:
            problems.append("精简响应仍包含 chunks")
        cited = set(answer.get("citations", []))
        if any(page["page"] not in cited for page in compact.get("pages", [])):
            problems.append("精简响应包含未引用的页")

        removed = await client.delete(f"/library/{document_id}")
        if removed.status_code != 204:
            problems.append(f"删除返回 HTTP {removed.status_code}")
        if (await client.post(route, data=fields)).status_code != 404:
            problems.append("删除后仍能按旧 ID 查询")

    citations = answer.get("citations")
    text = answer.get("answer", "")
    compact_answer = "".join(text.split()).casefold()
    if citations is None:
        problems.append("没有引用页码")
    else:
        if set(citations) != LIBRARY_EXPECTED_PAGES:
            problems.append(f"引用 {citations}，预期 {sorted(LIBRARY_EXPECTED_PAGES)}")
        if not all(
            any(term in compact_answer for term in alternatives)
            for alternatives in LIBRARY_EXPECTED_TERMS
        ):
            problems.append(f"答案不匹配：{text}")

    elapsed = perf_counter() - start
    label = "PASS" if not problems else "FAIL"
    note = f", 问题={'; '.join(problems)}" if problems else ""
    print(
        f"{label} {LIBRARY_CASE_NAME}: {elapsed:.2f}s, "
        f"citations={citations}, answer={text}{note}"
    )
    return not problems


TWO_COLUMN_CASE_NAME = "two_column_interleaved"
TWO_COLUMN_QUESTION = "商品签收后几天内可以寄回？"
TWO_COLUMN_LEFT = (
    "退货政策说明：",
    "商品可在签收后七天",
    "内寄回，逾期不予受理。",
    "寄回前请先联系客服",
    "登记订单号，谢谢。",
)
TWO_COLUMN_RIGHT = (
    "发票说明：",
    "订单完成后可在个人",
    "中心申请电子发票，",
    "三个工作日内开具，",
    "不提供纸质发票。",
)


async def check_two_column_case(client):
    """逐行交错的双栏 PDF：左栏句子被拆开，语义检索仍应命中并引用第 1 页。"""
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=595, height=842)
        for index in range(len(TWO_COLUMN_LEFT)):
            page.insert_text((30, 400 + index * 20), TWO_COLUMN_LEFT[index], fontname="china-s")
            page.insert_text(
                (320, 400 + index * 20), TWO_COLUMN_RIGHT[index], fontname="china-s"
            )
        content = pdf.tobytes()

    start = perf_counter()
    problems = []
    citations = None
    text = ""
    # 交错版面下关键词会失效，字符相似度和语义仍应命中。
    for label, fields in (
        ("语义", {"question": TWO_COLUMN_QUESTION, "semantic_search": "true"}),
        ("字符相似度", {"question": TWO_COLUMN_QUESTION, "query": "七天内寄回", "vector_search": "true"}),
    ):
        reply = await client.post(
            "/documents",
            files={"file": ("columns.pdf", content, "application/pdf")},
            data=fields,
        )
        body = response_body(reply)
        citations = body.get("citations")
        text = body.get("answer", "")
        if reply.status_code != 200:
            problems.append(f"{label}返回 HTTP {reply.status_code}")
        if set(citations or []) != {1}:
            problems.append(f"{label}引用 {citations}，预期 [1]")
        if not any(term in "".join(text.split()) for term in ("七天", "7天")):
            problems.append(f"{label}答案不匹配：{text}")
        print(f"  {label}: citations={citations}, answer={text}")

    elapsed = perf_counter() - start
    label = "PASS" if not problems else "FAIL"
    note = f", 问题={'; '.join(problems)}" if problems else ""
    print(
        f"{label} {TWO_COLUMN_CASE_NAME}: {elapsed:.2f}s, "
        f"citations={citations}, answer={text}{note}"
    )
    return not problems


async def run_evaluation(model, only=None):
    cases = select_cases(only)
    known = {case[0] for case in CASES} | {LIBRARY_CASE_NAME, TWO_COLUMN_CASE_NAME}
    unknown = [name for name in (only or []) if name not in known]
    if unknown:
        print(f"未知样例：{', '.join(unknown)}")
    run_library = only is None or LIBRARY_CASE_NAME in only
    run_two_column = only is None or TWO_COLUMN_CASE_NAME in only
    if not cases and not run_library and not run_two_column:
        print(f"没有匹配的样例。可用样例：{', '.join(sorted(known))}")
        return False

    passed = 0
    known_failures = 0
    local_model = {
        "SMARTDOCS_LLM_URL": "http://127.0.0.1:11434/v1/chat/completions",
        "SMARTDOCS_LLM_MODEL": model,
        "SMARTDOCS_LLM_API_KEY": "",
    }
    temp_root = Path(__file__).resolve().parent / "workspace_files" / "tmp"
    temp_root.mkdir(parents=True, exist_ok=True)
    # 文档库样例使用独立数据库，避免写入平时的演示库。
    with TemporaryDirectory(dir=temp_root) as folder, patch.dict(
        os.environ,
        {**local_model, "SMARTDOCS_DATABASE_PATH": str(Path(folder) / "library.sqlite3")},
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
            for case in cases:
                name, pages, question, expected_pages, expected_terms, *extra = case
                search = extra[0] if extra else {"mode": "semantic"}
                with pymupdf.open() as pdf:
                    for text in pages:
                        pdf.new_page().insert_text((30, 30), text, fontname="china-s")
                    pdf_bytes = pdf.tobytes()

                fields = {"question": question}
                if search["mode"] == "semantic":
                    fields["semantic_search"] = "true"
                else:
                    fields["query"] = search["query"]
                    if search["mode"] == "vector":
                        fields["vector_search"] = "true"

                start = perf_counter()
                status = None
                try:
                    reply = await client.post(
                        "/documents",
                        files={"file": ("evaluation.pdf", pdf_bytes, "application/pdf")},
                        data=fields,
                    )
                    status = reply.status_code
                    body = response_body(reply)
                except httpx.HTTPError as error:
                    body = {"detail": f"请求失败：{type(error).__name__}"}
                elapsed = perf_counter() - start
                citations = body.get("citations")
                answer = body.get("answer", "")
                if expected_terms:
                    compact_answer = "".join(answer.split()).casefold()
                    answer_matches = all(
                        any(term in compact_answer for term in alternatives)
                        for alternatives in expected_terms
                    )
                else:
                    answer_matches = answer in {
                        "文档中未检索到可用于回答的片段。",
                        "未能根据检索片段生成带页码的回答。",
                    }
                success = (
                    status == 200
                    and citations is not None
                    and set(citations) == expected_pages
                    and answer_matches
                )
                if success:
                    passed += 1
                    label = "XPASS" if search.get("xfail") else "PASS"
                elif search.get("xfail"):
                    known_failures += 1
                    label = "XFAIL"
                else:
                    label = "FAIL"
                matched_pages = [match["page"] for match in body.get("matches", [])]
                note = f", 已知问题={search['xfail']}" if label == "XFAIL" else ""
                print(
                    f"{label} {name} [{search['mode']}]: HTTP {status or 'ERR'} in {elapsed:.2f}s, "
                    f"retrieved={matched_pages}, expected pages={sorted(expected_pages)}, "
                    f"actual pages={citations}, "
                    f"answer={answer or body.get('detail')}{note}"
                )
            if run_library:
                try:
                    library_ok = await check_library_round_trip(client)
                except httpx.HTTPError as error:
                    print(f"FAIL {LIBRARY_CASE_NAME}: 请求失败：{type(error).__name__}")
                    library_ok = False
                if library_ok:
                    passed += 1

            if run_two_column:
                try:
                    two_column_ok = await check_two_column_case(client)
                except httpx.HTTPError as error:
                    print(f"FAIL {TWO_COLUMN_CASE_NAME}: 请求失败：{type(error).__name__}")
                    two_column_ok = False
                if two_column_ok:
                    passed += 1

    total = len(cases) + int(run_library) + int(run_two_column)
    failed = total - passed - known_failures
    print(f"{model}: passed {passed}/{total}, xfail {known_failures}, failed {failed}")
    return failed == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate SmartDocs AI on source-grounding cases.")
    parser.add_argument("--model", default="qwen2.5:1.5b", help="Local Ollama chat model")
    parser.add_argument("--only", nargs="+", metavar="样例名", help="只运行指定样例")
    args = parser.parse_args()
    raise SystemExit(0 if asyncio.run(run_evaluation(args.model, args.only)) else 1)
