"""引用数字核对：剔除与回答数字对不上的引用页。

回答里的数字比措辞容易核对：某引用页写了自己的数字、却完全没有回答里的数字，
说明它讲的是另一件事。页面完全没有数字时，要求与回答有共同英文单词或连续两字。

这里从旧版 ``main.py`` 移植而来，保持同样的判定规则，供新问答链路复用。
"""

import re

ANSWER_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
CHINESE_NUMBER = re.compile(r"[零〇一二两三四五六七八九十百千万亿壹贰叁肆伍陆柒捌玖拾佰仟]+")
CHINESE_DIGITS = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
    "壹": 1, "贰": 2, "叁": 3, "肆": 4, "伍": 5, "陆": 6, "柒": 7, "捌": 8, "玖": 9,
}
CHINESE_UNITS = {
    "十": 10, "拾": 10, "百": 100, "佰": 100, "千": 1000, "仟": 1000, "万": 10000
}
CHINESE_WEEK_DAYS = {
    "一": 7, "二": 14, "两": 14, "三": 21, "四": 28,
    "五": 35, "六": 42, "七": 49, "八": 56, "九": 63, "十": 70,
}
CHINESE_WEEK = re.compile(r"(?<!第)([一二两三四五六七八九十])\s*个?\s*(?:星期|周|礼拜)")
ENGLISH_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
ENGLISH_NUMBER_UNIT = re.compile(
    r"\b(" + "|".join(ENGLISH_NUMBER_WORDS) + r")\b\s+(?:business\s+)?(day|week|month|year)s?\b",
    re.IGNORECASE,
)
# 短且带这些字样的页通常是索引/目录干扰页，不作为依据引用。
INDEX_MARKERS = re.compile(r"索引|目录|标题|总览|提要")
INDEX_PAGE_MAX_LEN = 40


def is_index_page(text):
    text = (text or "").strip()
    return len(text) <= INDEX_PAGE_MAX_LEN and bool(INDEX_MARKERS.search(text))


def english_number_days(match):
    value = ENGLISH_NUMBER_WORDS[match.group(1).lower()]
    if match.group(2).lower() == "week":
        value *= 7
    return f" {value} "


def parse_chinese_number(token):
    total = 0
    section = 0
    digit = 0
    for char in token:
        if char in CHINESE_DIGITS:
            digit = CHINESE_DIGITS[char]
        elif char in CHINESE_UNITS:
            unit = CHINESE_UNITS[char]
            if unit == 10000:
                total += (section + digit) * unit
                section = 0
            else:
                section += (digit or 1) * unit
            digit = 0
        else:
            return None
    return total + section + digit


def text_numbers(text):
    """同时识别阿拉伯数字和中文数字，让「七天内」和「7 天」能直接比较。"""
    text = CHINESE_WEEK.sub(
        lambda match: f" {CHINESE_WEEK_DAYS[match.group(1)]} ", text
    )
    text = ENGLISH_NUMBER_UNIT.sub(english_number_days, text)
    numbers = set()
    for token in ANSWER_NUMBER.findall(text):
        numbers.add(token)
        if token.isdigit():
            numbers.add(str(int(token)))
    for token in CHINESE_NUMBER.findall(text):
        value = parse_chinese_number(token)
        if value is not None:
            numbers.add(str(value))
    return numbers


def shares_content(answer, text):
    """回答和页面是否有共同的英文单词或连续两字。"""
    answer_words = set(re.findall(r"[a-z]{3,}", answer.lower()))
    text_words = set(re.findall(r"[a-z]{3,}", text.lower()))
    if answer_words & text_words:
        return True
    answer_chars = re.findall(r"[\u3400-\u9fff]", answer)
    return any(
        answer_chars[index] + answer_chars[index + 1] in text
        for index in range(len(answer_chars) - 1)
    )


def drop_citations_without_answer_numbers(answer, citations, sources):
    """剔除与回答数字对不上的引用页；所有页都对不上时保留原引用。"""
    content = re.sub(r"第\s*\d+\s*页|page\s*\d+", "", answer, flags=re.IGNORECASE)
    numbers = text_numbers(content)
    if not numbers:
        return citations

    page_numbers = {source["page"]: text_numbers(source["text"]) for source in sources}
    page_texts = {source["page"]: source["text"] for source in sources}
    matched = [
        page
        for page in citations
        if page_numbers.get(page) and page_numbers[page] & numbers
    ]
    if not matched:
        # 模型引用的页都对不上回答数字时，改用确实包含这些数字的来源，
        # 避免把「7 天」指到只写了「3 个工作日」的页面上。
        repaired = [
            source["page"]
            for source in sources
            if text_numbers(source["text"]) & numbers
        ]
        if repaired:
            return list(dict.fromkeys(repaired))[:3]
        return citations

    kept = []
    for page in citations:
        if page_numbers.get(page):
            if page in matched:
                kept.append(page)
        elif shares_content(content, page_texts.get(page, "")) and not is_index_page(
            page_texts.get(page, "")
        ):
            kept.append(page)
    return kept
