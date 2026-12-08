"""领域证据守卫：价格、送达时效等旧版检查，避免模型拿无关片段作答。

这两个检查在旧版 ``main.generate_answer`` 里就有，移植到新链路后可以显著减少
「问了送达却拿发货时间作答」「问价格却拿别的报价作答」这类误答。
"""

import re

ARRIVAL_TERMS = r"送达|送到|到货|到达|收到|收货|签收"
TIME_QUESTION_TERMS = r"何时|什么时候|多久|几天|多少天|多长时间"
ARRIVAL_TIME_QUESTION = re.compile(
    rf"(?:{TIME_QUESTION_TERMS}).{{0,8}}(?:{ARRIVAL_TERMS})"
    rf"|(?:{ARRIVAL_TERMS})(?:时间|(?:需要|要)?(?:{TIME_QUESTION_TERMS}))"
)
DISPATCH_TERMS = re.compile(r"发货|寄出|发出|出库")
ARRIVAL_EVIDENCE = re.compile(ARRIVAL_TERMS)

PRICE_TERMS = r"费用|运费|价格|收费|月费|年费"
PRICE_QUESTION = re.compile(
    rf"(?:{PRICE_TERMS})(?:是|为|要)?多少|多少(?:钱|元|块钱|{PRICE_TERMS})"
)
PRICE_DIGITS = r"0-9０-９零〇一二两三四五六七八九十百千万亿壹贰叁肆伍陆柒捌玖拾佰仟"
PRICE_NUMBER = rf"[{PRICE_DIGITS}][{PRICE_DIGITS}.,，．]*"
PRICE_EVIDENCE = re.compile(
    rf"{PRICE_NUMBER}\s*(?:元|块钱|美元|欧元|英镑|港币)"
    rf"|(?:人民币|[¥￥$€£])\s*{PRICE_NUMBER}"
    r"|(?<!不)(?<!不是)(?:免费|免收|免运费|包邮)|不收费|不收取(?:费用|运费)|无需付费"
)

PRICING_INSTRUCTION = (
    "For prices, compare all sources before answering. If the question asks for separate "
    "prices under different conditions, answer every requested condition and cite each page. "
    "If prices conflict and no condition or date resolves the conflict, state that they "
    "conflict and report each amount with its page. Apply any year or condition stated in "
    "the question and cite only sources applicable to it."
)


def asking_price(question):
    return bool(PRICE_QUESTION.search(question))


def lacks_price_evidence(question, matches):
    """问价格，但片段里没有任何金额或免费表述。"""
    if not asking_price(question):
        return False
    return not any(PRICE_EVIDENCE.search(match["text"]) for match in matches)


def lacks_arrival_evidence(question, matches):
    """问送达时间，但片段里只有发货信息、没有送达信息。"""
    if not ARRIVAL_TIME_QUESTION.search(question):
        return False
    passages = [re.sub(r"\s+", "", match["text"]) for match in matches]
    has_dispatch = any(DISPATCH_TERMS.search(text) for text in passages)
    has_arrival = any(ARRIVAL_EVIDENCE.search(text) for text in passages)
    return has_dispatch and not has_arrival
