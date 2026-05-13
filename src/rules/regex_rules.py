import re

PATTERNS = {
    "PHONE": r"(?<![a-zA-Z0-9])(?:11[2-9]|191|190|(?:1800|1900)[\s.-]?\d{4,6}|\(?(?:(?:\+84|84|0)[\s.-]?)?(?:2[0-9]|3[2-9]|5[689]|7[0-9]|8[1-9]|9[0-9])\)?(?:[\s.-]?\d){7,8})(?![a-zA-Z0-9])",
    "EMAIL": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
    "DATE": r"\b(?:(?:ngày\s+)?\d{1,2}[/\.-]\d{1,2}[/\.-]\d{2,4}|(?:ngày\s+)?\d{1,2}\s*tháng\s*\d{1,2}(?:\s*năm\s*\d{2,4})?|tháng\s*\d{1,2}(?:\s*năm\s*\d{2,4})?|năm\s*\d{2,4}|(?:quý|q)\s*(?:\d|[IViv]{1,3})(?:[\s/\.-]?(?:năm\s*)?\d{2,4})?|(?:thứ\s*(?:hai|ba|tư|bốn|năm|sáu|bảy|[2-7])|chủ\s*nhật))\b",
    "TIME": r"(?<![\d.,])(?:[01]?\d|2[0-3])\s*(?::|h|giờ|g|\.)(?:\s*[0-5]\d(?:(?:\s*(?:phút|p))|(?:\'))?)?(?:\s*(?:am|pm|sáng|trưa|chiều|tối|đêm))?(?![\d])",
}


def apply_regex(text):
    results = []
    for entity_type, pattern in PATTERNS.items():
        matches = re.finditer(pattern, text, flags=re.IGNORECASE)
        for match in matches:
            results.append(
                {
                    "entity": match.group(),
                    "label": entity_type,
                    "start": match.start(),
                    "end": match.end(),
                }
            )
    return results


# Thử nghiệm
# text = "Hãy gọi cho tôi vào 8h hoặc 14h30 ngày mai theo số 028.3823.4567, tổng đài 1900 1525, hoặc di động 0901234567. Hạn chót là ngày 12-05-2024. Email: test_ner@gmail.com."

# print(apply_regex(text))
