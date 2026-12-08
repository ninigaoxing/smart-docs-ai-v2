"""构建 Stage 3 评测集：旧版 25 例 + 新增多文档 / 跨语言 / 不可回答 / 干扰页。

运行 `python eval/build_dataset.py` 生成 `eval/dataset.json`；评测器只读 JSON，
不依赖旧评估脚本。每个用例的字段：

- id / question / language / answerable
- documents: [{id, filename, pages: [每页正文]}]
- expected_sources: [{document_id, page}]（检索相关性真值）
- expected_terms: [[备选写法, ...], ...]（答案必须全部命中）
- notes
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluate_document_qa import CASES  # noqa: E402


def classify(question):
    return "zh" if re.search(r"[\u3400-\u9fff]", question) else "en"


def from_legacy(item):
    name, pages, question, expected_pages, expected_terms, *rest = item
    extras = rest[0] if rest else {}
    return {
        "id": name,
        "question": question,
        "documents": [{"id": name, "filename": f"{name}.pdf", "pages": list(pages)}],
        "expected_sources": [
            {"document_id": name, "page": page} for page in sorted(expected_pages)
        ],
        "expected_terms": [list(alternatives) for alternatives in expected_terms],
        "answerable": bool(expected_terms),
        "language": classify(question),
        "notes": extras.get("xfail", ""),
    }


def single(case_id, pages, question, expected_pages, expected_terms, *, filename=None):
    return {
        "id": case_id,
        "question": question,
        "documents": [
            {"id": case_id, "filename": filename or f"{case_id}.pdf", "pages": list(pages)}
        ],
        "expected_sources": [
            {"document_id": case_id, "page": page} for page in expected_pages
        ],
        "expected_terms": [list(alternatives) for alternatives in expected_terms],
        "answerable": bool(expected_terms),
        "language": classify(question),
        "notes": "",
    }


TWO_COLUMN_PAGE = (
    "退货政策说明： 发票说明： 商品可在签收后七天 订单完成后可在个人 "
    "内寄回，逾期不予受理。 中心申请电子发票， 寄回前请先联系客服 "
    "三个工作日内开具， 登记订单号，谢谢。 不提供纸质发票。"
)

EN_REFUND_PAGES = [
    "Shipping takes 3 business days.",
    "Refunds are available within 14 days of purchase.",
]

NEW_CASES = [
    single("en_refund_demo", EN_REFUND_PAGES, "How long do refunds take?", [2], [["14"]]),
    single("en_shipping_demo", EN_REFUND_PAGES, "How long does shipping take?", [1], [["3"]]),
    single(
        "zh_refund_semantic",
        ["退货期限只是索引标题。", "商品可在签收后七天内寄回。"],
        "退货期限是多少？",
        [2],
        [["七", "7"]],
    ),
    single("unanswerable_phone", EN_REFUND_PAGES, "客服电话是多少？", [], []),
    single(
        "unanswerable_weather",
        ["本手册介绍设备的使用说明。", "请勿在潮湿环境中使用。"],
        "今天天气怎么样？",
        [],
        [],
    ),
    {
        "id": "multi_doc_refund",
        "question": "退款需要多少天？",
        "documents": [
            {"id": "md_a", "filename": "shipping.pdf", "pages": ["Shipping takes 3 business days."]},
            {
                "id": "md_b",
                "filename": "refund.pdf",
                "pages": ["Refunds are available within 14 days of purchase."],
            },
        ],
        "expected_sources": [{"document_id": "md_b", "page": 1}],
        "expected_terms": [["14"]],
        "answerable": True,
        "language": "zh",
        "notes": "跨文档：答案只在第二份文档",
    },
    {
        "id": "multi_doc_conflict",
        "question": "退款期限是多少？",
        "documents": [
            {"id": "mc_a", "filename": "a.pdf", "pages": ["退款期限为签收后十四天。"]},
            {"id": "mc_b", "filename": "b.pdf", "pages": ["退款期限为签收后七天。"]},
        ],
        "expected_sources": [
            {"document_id": "mc_a", "page": 1},
            {"document_id": "mc_b", "page": 1},
        ],
        "expected_terms": [["十四", "14"], ["七", "7"]],
        "answerable": True,
        "language": "zh",
        "notes": "跨文档：两份文档给出不同期限",
    },
    single(
        "cross_language_zh_en",
        ["Refunds are available within 14 days of purchase."],
        "购买后多少天内可以退款？",
        [1],
        [["14"]],
    ),
    single(
        "distractor_heavy",
        [
            "本手册介绍设备的安装与使用。",
            "标准版和专业版均提供一年保修。",
            "设备需在干燥环境中使用。",
            "标准版最多支持 3 台设备，专业版最多支持 5 台设备。",
            "发票与配送说明按订单页面处理。",
        ],
        "专业版最多支持多少台设备？",
        [4],
        [["5台", "五台"]],
    ),
    single(
        "no_evidence_price",
        ["本手册只介绍设备外观。", "请勿自行拆机。"],
        "更换电池多少钱？",
        [],
        [],
    ),
    single(
        "en_unanswerable",
        EN_REFUND_PAGES,
        "What is the support phone number?",
        [],
        [],
    ),
    single(
        "zh_table_pro",
        ["会员价格表：下表列出各版本月费。", "基础版 29元。", "专业版 59元。"],
        "专业版多少钱？",
        [3],
        [["59"]],
    ),
    single(
        "zh_table_enterprise",
        ["产品价格表\n基础版 29元\n专业版 59元\n企业版 199元。"],
        "企业版多少钱？",
        [1],
        [["199"]],
    ),
    single(
        "zh_warranty_cross",
        ["保修期内更换电池免费。", "保修期外更换电池五十元。"],
        "保修期内外更换电池分别多少钱？",
        [1, 2],
        [["免费"], ["五十", "50"]],
    ),
    single(
        "zh_conditional_price",
        ["保修期内更换电池免费。保修期外更换电池五十元。加急维修另外报价。"],
        "保修期外更换电池多少钱？",
        [1],
        [["五十", "50"]],
    ),
    single(
        "zh_week_refund",
        ["商品可在签收后七天内寄回。"],
        "签收后多久可以退货？",
        [1],
        [["七", "7"]],
    ),
    single(
        "zh_index_vs_answer",
        ["退货期限只是索引标题。", "商品可在签收后七天内寄回。"],
        "签收后几天内可以寄回？",
        [2],
        [["七", "7"]],
    ),
    single(
        "en_week",
        [
            "Shipping takes 3 business days.",
            "Refunds are available within two weeks of purchase.",
        ],
        "How many days do customers have to request a refund?",
        [2],
        [["14", "两周", "twoweeks"]],
    ),
    single(
        "zh_mixed_language",
        [
            "Refunds are available within 14 days of purchase.",
            "会员续费按年度收取，不支持按月付费。",
            "Shipping takes 3 business days.",
        ],
        "购买后多少天内可以退款？",
        [1],
        [["14"]],
    ),
    single(
        "two_column_interleaved",
        [TWO_COLUMN_PAGE],
        "商品签收后几天内可以寄回？",
        [1],
        [["七天", "7天"]],
    ),
    single(
        "library_round_trip",
        EN_REFUND_PAGES,
        "How many business days does shipping take?",
        [1],
        [["3businessdays", "3个工作日", "三个工作日"]],
    ),
]


def main():
    cases = [from_legacy(item) for item in CASES] + NEW_CASES
    target = Path(__file__).resolve().parent / "dataset.json"
    target.write_text(
        json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    answerable = sum(1 for case in cases if case["answerable"])
    print(
        f"写入 {target.name}：{len(cases)} 例（可回答 {answerable}，不可回答 {len(cases) - answerable}）"
    )
    languages = {}
    for case in cases:
        languages[case["language"]] = languages.get(case["language"], 0) + 1
    print("语言分布：", languages)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
