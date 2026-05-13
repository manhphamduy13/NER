# Combine Trie and Rules to output NER results
# ner_engine.py
# Engine chính của hệ thống NER tiếng Việt (Rule-based, không AI/ML)
# Phối hợp Tokenizer, Aho-Corasick, Regex, và Context Rules để trích xuất thực thể

from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .tokenizer import Token, Tokenizer

from ..data_structures.aho_corasick import AhoCorasick

# ─────────────────────────────────────────────────────────────────────────────
# Regex Patterns (từ rules/regex_patterns.py)
# ─────────────────────────────────────────────────────────────────────────────

REGEX_PATTERNS: Dict[str, str] = {
    "PHONE": (
        r"(?<![a-zA-Z0-9])"
        r"(?:11[2-9]|191|190|(?:1800|1900)[\s.\-]?\d{4,6}"
        r"|\(?(?:(?:\+84|84|0)[\s.\-]?)?(?:2[0-9]|3[2-9]|5[689]|7[0-9]|8[1-9]|9[0-9])\)?"
        r"(?:[\s.\-]?\d){7,8})"
        r"(?![a-zA-Z0-9])"
    ),
    "EMAIL": r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
    "DATE": (
        r"\b(?:"
        r"(?:ngày\s+)?\d{1,2}[/\.\-]\d{1,2}[/\.\-]\d{2,4}"
        r"|(?:ngày\s+)?\d{1,2}\s*tháng\s*\d{1,2}(?:\s*năm\s*\d{2,4})?"
        r"|tháng\s*\d{1,2}(?:\s*năm\s*\d{2,4})?"
        r"|năm\s*\d{2,4}"
        r"|(?:quý|q)\s*(?:\d|[IViv]{1,3})(?:[\s/\.\-]?(?:năm\s*)?\d{2,4})?"
        r"|(?:thứ\s*(?:hai|ba|tư|bốn|năm|sáu|bảy|[2-7])|chủ\s*nhật)"
        r")\b"
    ),
    "TIME": (
        r"(?<![\d.,])"
        r"(?:[01]?\d|2[0-3])\s*(?::|h|giờ|g|\.)(?:\s*[0-5]\d(?:(?:\s*(?:phút|p))|(?:\'))?)?"
        r"(?:\s*(?:am|pm|sáng|trưa|chiều|tối|đêm))?"
        r"(?![\d])"
    ),
}

# Ký tự dấu câu cần strip khỏi cuối span thực thể
_TRAILING_PUNCT = frozenset(",.;:!?\"'»›）)】]")


# ─────────────────────────────────────────────────────────────────────────────
# Entity dataclass
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class Entity:
    """Một thực thể được trích xuất từ văn bản."""

    word: str  # Văn bản gốc của thực thể
    label: (
        str  # Loại thực thể: PERSON, LOCATION, ORGANIZATION, DATE, PHONE, EMAIL, TIME
    )
    start: int  # Vị trí bắt đầu trong văn bản gốc
    end: int  # Vị trí kết thúc (không bao gồm)
    source: str = ""  # Nguồn nhận diện: "dict", "regex", "context"
    score: float = 1.0  # Độ tin cậy (1.0 = chắc chắn, 0.5 = từ context rules)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "word": self.word,
            "label": self.label,
            "start": self.start,
            "end": self.end,
            "source": self.source,
            "score": self.score,
        }

    def __repr__(self) -> str:
        return f"Entity({self.word!r}, {self.label}, {self.start}:{self.end})"


# ─────────────────────────────────────────────────────────────────────────────
# Built-in name seeds (fallback khi file thiếu)
# Họ, tên lót và tên đơn Việt phổ biến — đủ để dynamic person hoạt động
# ngay cả khi persons_surname.txt / persons_name_parts.txt chưa đầy đủ.
# ─────────────────────────────────────────────────────────────────────────────

_BUILTIN_SURNAMES: frozenset = frozenset(
    {
        # Họ phổ biến nhất
        "nguyễn",
        "trần",
        "lê",
        "phạm",
        "hoàng",
        "huỳnh",
        "phan",
        "vũ",
        "võ",
        "đặng",
        "bùi",
        "đỗ",
        "hồ",
        "ngô",
        "dương",
        "lý",
        "trương",
        "đinh",
        "tô",
        "cao",
        "lưu",
        "tạ",
        "lương",
        "đào",
        "vương",
        "mạc",
        "châu",
        "thái",
        "tống",
        "từ",
        "liêu",
        "đoàn",
        "nghiêm",
        "thân",
        "đàm",
        "khuất",
        "doãn",
        "ân",
        "lư",
    }
)

_BUILTIN_NAME_PARTS: frozenset = frozenset(
    {
        # Tên lót (middle name) cực phổ biến
        "văn",
        "thị",
        "hữu",
        "đức",
        "công",
        "quốc",
        "minh",
        "thanh",
        "ngọc",
        "xuân",
        "thu",
        "đình",
        "trung",
        "hoài",
        "bảo",
        "kim",
        "phú",
        "gia",
        "nhật",
        "mỹ",
        "anh",
        "tiến",
        "phước",
        "hồng",
        "quang",
        "tuấn",
        "khánh",
        "thành",
        "viết",
        "trọng",
        "tấn",
        "duy",
        "khắc",
        "chí",
        "vĩnh",
        "hòa",
        "thế",
        "long",
        "sơn",
        "hải",
        "bình",
        "phương",
        "ý",
        "lệ",
    }
)

_BUILTIN_GIVEN_NAMES: frozenset = frozenset(
    {
        # Tên (last name) đơn phổ biến — nam & nữ
        "an",
        "bình",
        "chi",
        "dũng",
        "đạt",
        "đức",
        "giang",
        "hà",
        "hải",
        "hằng",
        "hiếu",
        "hoa",
        "hoàng",
        "hùng",
        "hương",
        "khoa",
        "khánh",
        "lan",
        "linh",
        "loan",
        "long",
        "mai",
        "minh",
        "nam",
        "nga",
        "ngân",
        "nhung",
        "oanh",
        "phong",
        "phương",
        "quân",
        "quỳnh",
        "sơn",
        "tài",
        "thảo",
        "tiên",
        "trang",
        "tuấn",
        "tú",
        "uyên",
        "vy",
        "yến",
        "dung",
        "hạnh",
        "lam",
        "my",
        "mỹ",
        "như",
        "nhi",
        "phúc",
        "thư",
        "trâm",
        "trinh",
        "trúc",
        "vân",
        "xuân",
        "bảo",
        "khôi",
        "lộc",
        "nhân",
        "thiện",
        "thịnh",
        "toàn",
        "trí",
        "việt",
        "vũ",
        "đăng",
        "hậu",
        "kiên",
        "mạnh",
        "nghĩa",
        "ninh",
        "quốc",
        "thắng",
        "tùng",
        "tuyến",
        "ý",
    }
)


def _strip_trailing_punct(text: str, original: str, base_start: int) -> Tuple[str, int]:
    """
    Bỏ dấu câu và khoảng trắng thừa ở cuối một span text.

    Returns:
        (stripped_text, new_end) — end được tính lại theo vị trí trong original.
    """
    stripped = text.rstrip(",.;:!?\"'»›）)】] \t")
    new_end = base_start + len(stripped)
    return stripped, new_end


# ─────────────────────────────────────────────────────────────────────────────
# NEREngine
# ─────────────────────────────────────────────────────────────────────────────


class NEREngine:
    """
    Engine tổng hợp cho NER tiếng Việt (Rule-based).

    Pipeline xử lý:
        1. Normalize & Tokenize văn bản đầu vào.
        2. Regex scan → trích xuất PHONE, EMAIL, DATE, TIME.
        3. Aho-Corasick scan → trích xuất PERSON, LOCATION, ORGANIZATION từ từ điển.
        4. Context Rules → nâng cấp / gán nhãn các cụm chữ hoa chưa được nhận diện.
        5. Conflict Resolution (Longest Match, No Overlap) → trả về danh sách Entity.

    Cách dùng:
        engine = NEREngine()
        engine.load_dictionary("data/dictionaries/persons.txt", "PERSON")
        engine.load_dictionary("data/dictionaries/locations.txt", "LOCATION")
        engine.load_dictionary("data/dictionaries/organizations.txt", "ORGANIZATION")
        results = engine.extract("Sáng 15/08/2023, ông Phạm Nhật Vượng của Vingroup có mặt tại Hà Nội.")
    """

    def __init__(
        self,
        dict_dir: Optional[str] = None,
        use_context_rules: bool = True,
        context_window: int = 3,
        min_entity_length: int = 2,
    ) -> None:
        """
        Args:
            dict_dir:           Đường dẫn thư mục chứa từ điển (tự động load nếu có).
            use_context_rules:  Bật/tắt context rules (prefix/suffix indicators).
            context_window:     Số token nhìn trước/sau để áp dụng context rules.
            min_entity_length:  Độ dài tối thiểu của thực thể (ký tự, sau khi strip).
        """
        self.tokenizer = Tokenizer(keep_whitespace=False, keep_punctuation=True)
        self.ac = AhoCorasick(lowercase=True, normalize_unicode=True)
        self.use_context_rules = use_context_rules
        self.context_window = context_window
        self.min_entity_length = min_entity_length

        self.surnames: set = set(_BUILTIN_SURNAMES)
        self.name_parts: set = set(_BUILTIN_NAME_PARTS)
        self.names: set = set(_BUILTIN_GIVEN_NAMES)
        if dict_dir:
            self._load_person_name_dicts(dict_dir)

    def _load_person_name_dicts(self, dict_dir: str) -> None:
        """Load surname, name part, and name dictionaries for dynamic person name recognition."""

        def load_file(filename: str) -> set:
            path = os.path.join(dict_dir, filename)
            if os.path.isfile(path):
                with open(path, encoding="utf-8") as f:
                    return set(
                        line.strip().lower()
                        for line in f
                        if line.strip() and not line.startswith("#")
                    )
            return set()

        self.surnames = load_file("persons_surname.txt")
        self.name_parts = load_file("persons_name_parts.txt")

        persons_path = os.path.join(dict_dir, "persons.txt")
        self.names = set()
        if os.path.isfile(persons_path):
            with open(persons_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        parts = line.lower().split()
                        if parts:
                            self.names.add(parts[-1])

        # Merge built-in seeds — đảm bảo họ/tên phổ biến luôn có dù file thiếu
        self.surnames |= _BUILTIN_SURNAMES
        self.name_parts |= _BUILTIN_NAME_PARTS
        self.names |= _BUILTIN_GIVEN_NAMES

        self._prefix_indicators: Dict[str, List[str]] = {}
        self._suffix_indicators: Dict[str, List[str]] = {}
        self._load_context_rules()

        if dict_dir:
            self.load_dictionary_dir(dict_dir)

    # ── Từ điển ─────────────────────────────────────────────────────────────

    def load_dictionary(self, filepath: str, entity_type: str) -> int:
        """
        Nạp file từ điển (.txt, mỗi dòng một mục) vào Aho-Corasick.

        Args:
            filepath:    Đường dẫn file từ điển.
            entity_type: Nhãn thực thể tương ứng (VD: "PERSON").

        Returns:
            Số từ đã nạp thành công.
        """
        count = 0
        with open(filepath, encoding="utf-8") as f:
            for line in f:
                entry = line.strip()
                if entry and not entry.startswith("#"):
                    try:
                        self.ac.add_pattern(entry, value=entity_type)
                        count += 1
                    except ValueError:
                        pass

                    if entity_type == "LOCATION":
                        lowered = entry.lower()
                        prefixes = ["tỉnh ", "thành phố ", "tp. ", "tp "]
                        for prefix in prefixes:
                            if lowered.startswith(prefix):
                                variant = entry[len(prefix) :].strip()
                                if variant:
                                    try:
                                        self.ac.add_pattern(variant, value=entity_type)
                                        count += 1
                                    except ValueError:
                                        pass
        self.ac._built = False
        return count

    def load_dictionary_dir(self, dir_path: str) -> Dict[str, int]:
        """
        Tự động load toàn bộ từ điển trong thư mục.
        Tên file quy ước: persons.txt, locations.txt, organizations.txt.

        Returns:
            Dict {entity_type: số từ đã nạp}.
        """
        FILE_MAP = {
            "persons.txt": "PERSON",
            "locations.txt": "LOCATION",
            "organizations.txt": "ORGANIZATION",
            "date.txt": "DATE",
        }
        summary: Dict[str, int] = {}
        for filename, label in FILE_MAP.items():
            path = os.path.join(dir_path, filename)
            if os.path.isfile(path):
                summary[label] = self.load_dictionary(path, label)

        return summary

    def add_entries(self, entries: List[str], entity_type: str) -> None:
        """Thêm trực tiếp danh sách entry vào từ điển (không cần file)."""
        for entry in entries:
            try:
                self.ac.add_pattern(entry, value=entity_type)
            except ValueError:
                pass
        self.ac._built = False

    # ── Context Rules ────────────────────────────────────────────────────────

    def _load_context_rules(self) -> None:
        """Import PREFIX_INDICATORS và SUFFIX_INDICATORS từ rules/context_rules.py."""
        try:
            from ..rules.context_rules import (  # type: ignore
                PREFIX_INDICATORS,
                SUFFIX_INDICATORS,
            )

            self._prefix_indicators = {
                k: [unicodedata.normalize("NFC", v.lower()) for v in vs]
                for k, vs in PREFIX_INDICATORS.items()
            }
            self._suffix_indicators = {
                k: [unicodedata.normalize("NFC", v.lower()) for v in vs]
                for k, vs in SUFFIX_INDICATORS.items()
            }
        except ImportError:
            pass

    # ── Pipeline chính ───────────────────────────────────────────────────────

    def extract(self, text: str) -> List[Entity]:
        """
        Trích xuất toàn bộ thực thể từ văn bản đầu vào.

        Args:
            text: Văn bản tiếng Việt cần phân tích.

        Returns:
            Danh sách Entity theo thứ tự xuất hiện, không chồng lấp (no overlap).
        """
        if not text or not text.strip():
            return []

        norm_text = unicodedata.normalize("NFC", text)

        entities: List[Entity] = self._apply_regex(norm_text)
        entities += self._apply_dictionary(norm_text)
        entities += self._apply_dynamic_person(norm_text)

        if self.use_context_rules:
            entities += self._apply_context_rules(norm_text)

        return self._resolve_conflicts(entities, norm_text)

    def _apply_dynamic_person(self, text: str) -> List[Entity]:
        """
        Nhận diện tên người động bằng cách ghép họ, tên lót, tên từ dictionary.

        Xử lý đúng danh sách tên ngăn cách bởi dấu phẩy hoặc "và/hoặc":
            "Nguyễn Thành Đạt, Huỳnh Mỹ Tiên và Bùi Khánh Vy"
        → tách thành sub-group riêng, match từng tên độc lập.

        Fallback heuristic: nếu dict không match được nhưng group 2-4 token
        đều viết hoa và đứng trong list context (có separator hai bên hoặc
        ngay sau prefix PERSON indicator), vẫn emit với score=0.7.
        """
        tokens = self.tokenizer.tokenize(text)
        content_tokens = [t for t in tokens if not t.is_whitespace and not t.is_punct]
        results: List[Entity] = []
        n = len(content_tokens)

        _SEP_RE = re.compile(r"[,;]|(\bvà\b|\bhoặc\b|\bor\b)", re.IGNORECASE)
        # Prefix indicators PERSON để detect list context ("gồm có", "gồm", "như")
        _LIST_PREFIX_RE = re.compile(
            r"\b(gồm\s+có|gồm|bao\s+gồm|như|gặp|đón|cùng|gặp\s+nhau)\s*$"
            r"|[,;]\s*$"  # đứng sau dấu phẩy/chấm phẩy
            r"|(\bvà\b|\bhoặc\b)\s*$",  # đứng sau "và" / "hoặc"
            re.IGNORECASE,
        )

        def _has_separator(t_prev: "Token", t_next: "Token") -> bool:
            gap = text[t_prev.end : t_next.start]
            return bool(_SEP_RE.search(gap))

        def _is_after_list_prefix(first_tok: "Token") -> bool:
            """Kiểm tra token đầu group có đứng sau từ giới thiệu danh sách không."""
            prefix_text = unicodedata.normalize("NFC", text[: first_tok.start]).lower()
            return bool(_LIST_PREFIX_RE.search(prefix_text))

        def _try_match_group(
            group: List["Token"],
            in_list_context: bool = False,
        ) -> None:
            """
            Thử tất cả cách tách [họ]+[tên lót]*+[tên] cho một group.

            Nếu dict check thành công → score=0.9 (source=dynamic).
            Nếu fail nhưng in_list_context và group 2-4 token viết hoa → score=0.7 (source=heuristic).
            """
            if len(group) < 2:
                return

            # ── Dict match ──────────────────────────────────────────────────
            for split1 in range(1, len(group) + 1):
                for split2 in range(split1, len(group)):
                    surname_tokens = [t.lower for t in group[:split1]]
                    middle_tokens = [t.lower for t in group[split1:split2]]
                    given_tokens = [t.lower for t in group[split2:]]

                    if not surname_tokens or not given_tokens:
                        continue

                    surname_ok = all(t in self.surnames for t in surname_tokens)
                    middle_ok = not middle_tokens or all(
                        t in self.name_parts for t in middle_tokens
                    )
                    given_ok = all(
                        t in self.names or t in self.name_parts for t in given_tokens
                    )

                    if surname_ok and middle_ok and given_ok:
                        span_start = group[0].start
                        span_end = group[-1].end
                        span_text = text[span_start:span_end]
                        pretty = " ".join(w.capitalize() for w in span_text.split())
                        results.append(
                            Entity(
                                word=pretty,
                                label="PERSON",
                                start=span_start,
                                end=span_end,
                                source="dynamic",
                                score=0.9,
                            )
                        )
                        return  # match rồi, không cần fallback

            # ── Heuristic fallback ───────────────────────────────────────────
            # Chỉ áp dụng khi: đang trong list context + group 2-4 token + tất cả viết hoa
            if (
                in_list_context
                and 2 <= len(group) <= 4
                and all(t.is_capitalized or t.is_all_caps for t in group)
            ):
                # Kiểm tra thêm: ít nhất họ (token đầu) phải là họ Việt phổ biến
                # hoặc token cuối là tên Việt phổ biến — tránh nhận địa danh/tổ chức
                first_lower = group[0].lower
                last_lower = group[-1].lower
                first_is_vn = first_lower in self.surnames or first_lower in {
                    "huỳnh",
                    "trương",
                    "đặng",
                    "lương",
                    "đinh",
                    "mạc",
                    "tạ",
                    "đàm",
                    "nghiêm",
                    "doãn",
                    "thân",
                    "cao",
                    "lư",
                    "châu",
                    "ân",
                    "khuất",
                    "liêu",
                    "thái",
                    "tô",
                    "từ",
                }
                last_is_vn = (
                    last_lower in self.names
                    or last_lower in self.name_parts
                    or last_lower
                    in {
                        "vy",
                        "my",
                        "mỹ",
                        "lan",
                        "hoa",
                        "mai",
                        "linh",
                        "hằng",
                        "ngân",
                        "yến",
                        "thảo",
                        "trang",
                        "hương",
                        "loan",
                        "nhung",
                        "dung",
                        "giang",
                        "phương",
                        "minh",
                        "hùng",
                        "dũng",
                        "khoa",
                        "long",
                        "tuấn",
                        "hải",
                        "sơn",
                        "nam",
                        "bình",
                        "đức",
                        "thành",
                    }
                )
                if first_is_vn or last_is_vn:
                    span_start = group[0].start
                    span_end = group[-1].end
                    span_text = text[span_start:span_end]
                    pretty = " ".join(w.capitalize() for w in span_text.split())
                    results.append(
                        Entity(
                            word=pretty,
                            label="PERSON",
                            start=span_start,
                            end=span_end,
                            source="dynamic",
                            score=0.7,
                        )
                    )

        i = 0
        while i < n:
            tok = content_tokens[i]
            if not (tok.is_capitalized or tok.is_all_caps):
                i += 1
                continue

            # Kiểm tra token này có đứng sau ORG indicator không
            org_indicators = self._prefix_indicators.get("ORGANIZATION", [])
            if org_indicators and i - 1 >= 0:
                if (
                    self._match_indicator_backward(
                        content_tokens, i - 1, org_indicators
                    )
                    > 0
                ):
                    i += 1
                    continue

            # Gom chuỗi token viết hoa liên tiếp, dừng tại separator
            j = i + 1
            while j < n and (
                content_tokens[j].is_capitalized or content_tokens[j].is_all_caps
            ):
                gap_text = text[content_tokens[j - 1].end : content_tokens[j].start]
                if re.search(r"[\.\!\?\n]", gap_text):
                    break
                if _has_separator(content_tokens[j - 1], content_tokens[j]):
                    break
                j += 1

            raw_group = content_tokens[i:j]
            advance_to = j

            # Detect list context: token đầu group đứng sau "gồm có / gồm / như..."
            # hoặc đứng sau separator (tức là đây là phần tử trong danh sách)
            in_list = _is_after_list_prefix(raw_group[0])

            # Tách raw_group thành sub-groups tại separator
            sub_groups: List[List["Token"]] = []
            cur: List["Token"] = []
            for k, t in enumerate(raw_group):
                if k > 0 and _has_separator(raw_group[k - 1], t):
                    if cur:
                        sub_groups.append(cur)
                    cur = [t]
                else:
                    cur.append(t)
            if cur:
                sub_groups.append(cur)

            # Nếu có nhiều hơn 1 sub-group → đây là danh sách → in_list = True
            if len(sub_groups) > 1:
                in_list = True

            for sg in sub_groups:
                _try_match_group(sg, in_list_context=in_list)

            i = advance_to

        return results

    # ── Bước 1: Regex ────────────────────────────────────────────────────────

    def _apply_regex(self, text: str) -> List[Entity]:
        """Quét text bằng các regex pattern (DATE, TIME, PHONE, EMAIL)."""
        results: List[Entity] = []
        for label, pattern in REGEX_PATTERNS.items():
            for m in re.finditer(pattern, text, flags=re.IGNORECASE):
                word = m.group()
                if len(word.strip()) >= self.min_entity_length:
                    results.append(
                        Entity(
                            word=word,
                            label=label,
                            start=m.start(),
                            end=m.end(),
                            source="regex",
                            score=1.0,
                        )
                    )
        return results

    # ── Bước 2: Dictionary ───────────────────────────────────────────────────

    def _apply_dictionary(self, text: str) -> List[Entity]:
        """
        Quét text bằng Aho-Corasick, áp dụng Longest Match.
        Aho-Corasick tìm kiếm trên text đã lowercase, nhưng ta lấy span gốc từ text.
        """
        self.ac.build()
        raw_matches = self.ac.search(text)

        entities: List[Entity] = []
        for start, end, _pat, label in raw_matches:
            word = text[start:end]
            if len(word.strip()) < self.min_entity_length:
                continue
            if start > 0 and text[start - 1].isalnum():
                continue
            if end < len(text) and text[end].isalnum():
                continue

            word_lower = unicodedata.normalize("NFC", word).lower()

            # FIX: "anh" chỉ nhận là LOCATION khi có "nước/vương quốc" phía trước
            if label == "LOCATION" and word_lower == "anh":
                prefix_text = unicodedata.normalize("NFC", text[:start]).lower()
                if not re.search(r"(nước|vương quốc)\s*$", prefix_text):
                    continue

            # FIX: Bỏ check block "Quốc Khánh" — luôn nhận diện là PERSON
            # (context "lễ/dịp lễ" không ảnh hưởng đến việc đây là tên người)

            entities.append(
                Entity(
                    word=word,
                    label=label,
                    start=start,
                    end=end,
                    source="dict",
                    score=1.0,
                )
            )
        return entities

    # ── Bước 3: Context Rules ────────────────────────────────────────────────

    def _apply_context_rules(self, text: str) -> List[Entity]:
        """
        Duyệt danh sách token, kiểm tra prefix/suffix indicators.
        Nếu token N là indicator → nhìn về phía sau (hoặc trước) để gán nhãn
        cho cụm token viết hoa tiếp theo (hoặc đứng trước).

        Chỉ gán nhãn nếu cụm đó CHƯA được nhận diện bởi dict/regex
        (sẽ được lọc ở bước Conflict Resolution).
        """
        if not self._prefix_indicators and not self._suffix_indicators:
            return []

        tokens = self.tokenizer.tokenize(text)
        content_tokens = [t for t in tokens if not t.is_whitespace and not t.is_punct]

        results: List[Entity] = []
        used_ranges: List[Tuple[int, int]] = []

        for i, tok in enumerate(content_tokens):
            # ── Prefix: tok là indicator, cụm chữ hoa đứng SAU ──
            for label, indicators in self._prefix_indicators.items():
                indicator_len = self._match_indicator_forward(
                    content_tokens, i, indicators, label=label
                )
                if indicator_len:
                    next_idx = i + indicator_len
                    if next_idx < len(content_tokens):
                        gap = text[
                            content_tokens[i + indicator_len - 1]
                            .end : content_tokens[next_idx]
                            .start
                        ]
                        if re.search(r"[\.\!\?\n]", gap):
                            continue
                    if label == "ORGANIZATION":
                        cap_span = self._collect_org_forward(
                            content_tokens, next_idx, text
                        )
                    elif label == "EVENT":
                        cap_span = self._collect_event_forward(
                            content_tokens, next_idx, text
                        )
                    elif label == "PERSON":
                        cap_span = self._collect_person_forward(
                            content_tokens, next_idx
                        )
                    elif label == "LOCATION":
                        # Dùng org-style để bắt tên có từ thường xen giữa
                        # VD: "Trung tâm Hội nghị White Palace"
                        cap_span = self._collect_org_forward(
                            content_tokens, next_idx, text
                        )
                    else:
                        cap_span = self._collect_capitalized_forward(
                            content_tokens, next_idx, text
                        )
                    if cap_span:
                        if label in {"ORGANIZATION", "EVENT"}:
                            # Bao gồm indicator: "Đại học Bách khoa", "Công ty GreenFuture"
                            span_start = content_tokens[i].start
                            span_end = cap_span[-1].end
                        else:
                            # PERSON, LOCATION: chỉ lấy phần tên, không kèm indicator
                            span_start = cap_span[0].start
                            span_end = cap_span[-1].end

                        span_text = text[span_start:span_end]

                        # FIX: Strip dấu câu/khoảng trắng thừa ở cuối span
                        span_text, span_end = _strip_trailing_punct(
                            span_text, text, span_start
                        )

                        if len(
                            span_text.strip()
                        ) >= self.min_entity_length and not self._overlaps_any(
                            span_start, span_end, used_ranges
                        ):
                            results.append(
                                Entity(
                                    word=span_text,
                                    label=label,
                                    start=span_start,
                                    end=span_end,
                                    source="context",
                                    score=0.75,
                                )
                            )
                            used_ranges.append((span_start, span_end))
                    break

            # ── Suffix: tok là indicator, cụm chữ hoa đứng TRƯỚC ──
            for label, indicators in self._suffix_indicators.items():
                indicator_len = self._match_indicator_backward(
                    content_tokens, i, indicators
                )
                if indicator_len:
                    prev_idx = i - indicator_len
                    if prev_idx >= 0:
                        gap = text[
                            content_tokens[prev_idx]
                            .end : content_tokens[prev_idx + 1]
                            .start
                        ]
                        if re.search(r"[\.\!\?\n]", gap):
                            continue
                    cap_span = self._collect_capitalized_backward(
                        content_tokens, i - indicator_len
                    )
                    if cap_span:
                        span_start = cap_span[0].start
                        span_end = cap_span[-1].end
                        span_text = text[span_start:span_end]

                        # FIX: Strip dấu câu thừa ở cuối suffix span
                        span_text, span_end = _strip_trailing_punct(
                            span_text, text, span_start
                        )

                        if len(
                            span_text.strip()
                        ) >= self.min_entity_length and not self._overlaps_any(
                            span_start, span_end, used_ranges
                        ):
                            results.append(
                                Entity(
                                    word=span_text,
                                    label=label,
                                    start=span_start,
                                    end=span_end,
                                    source="context",
                                    score=0.75,
                                )
                            )
                            used_ranges.append((span_start, span_end))
                    break

        return results

    def _collect_capitalized_forward(
        self, tokens: List[Token], start_idx: int, text: str
    ) -> List[Token]:
        """Thu thập chuỗi token viết hoa liên tiếp từ vị trí start_idx trở đi."""
        span: List[Token] = []
        max_window = max(self.context_window, 4)
        for tok in tokens[start_idx : start_idx + max_window]:
            if span:
                gap_text = text[span[-1].end : tok.start]
                if re.search(r"[,;!?\n]", gap_text):
                    break
                if "." in gap_text and not re.fullmatch(r"\s*\.\s*", gap_text):
                    break
            if tok.is_capitalized or tok.is_all_caps:
                span.append(tok)
            else:
                break
        return span

    def _collect_org_forward(
        self, tokens: List[Token], start_idx: int, text: str
    ) -> List[Token]:
        """
        Thu thập tên tổ chức: bắt đầu bằng chữ hoa, cho phép nối chữ thường
        giữa các chữ hoa. Dấu câu và số ở cuối bị loại bỏ.

        Dừng ngay khi gap text chứa dấu phẩy hoặc dấu câu phân tách (,;!?\n)
        để tránh nuốt tên người/tổ chức tiếp theo sau dấu phẩy.
        Tối đa 1 token chữ thường liên tiếp được phép làm từ nối.
        """
        span: List[Token] = []
        max_window = max(self.context_window, 6)
        consecutive_lower = 0  # đếm từ thường liên tiếp hiện tại

        for idx, tok in enumerate(tokens[start_idx : start_idx + max_window]):
            if span:
                gap_text = text[span[-1].end : tok.start]
                # Dừng nếu gap chứa dấu phân tách câu hoặc dấu phẩy
                if re.search(r"[,;!?\n]", gap_text):
                    break
                # Dừng nếu có dấu chấm không phải viết tắt (VD: "TP.")
                if "." in gap_text and not re.fullmatch(r"\s*\.\s*", gap_text):
                    break

            if not span:
                if tok.is_capitalized or tok.is_all_caps:
                    span.append(tok)
                    consecutive_lower = 0
                else:
                    break
                continue

            if tok.is_capitalized or tok.is_all_caps:
                span.append(tok)
                consecutive_lower = 0
                continue

            # Chữ thường: chỉ cho phép tối đa 1 token làm từ nối,
            # và chỉ khi token tiếp theo là chữ hoa
            if consecutive_lower < 1:
                next_idx = start_idx + idx + 1
                if next_idx < len(tokens):
                    next_tok = tokens[next_idx]
                    if next_tok.is_capitalized or next_tok.is_all_caps:
                        span.append(tok)
                        consecutive_lower += 1
                        continue
            break

        # Bỏ token punct/số ở cuối span
        while span and (span[-1].is_punct or span[-1].is_number):
            span.pop()

        return span

    def _collect_event_forward(
        self, tokens: List[Token], start_idx: int, text: str
    ) -> List[Token]:
        """Thu thập tên sự kiện sau indicator (bắt đầu bằng chữ hoa)."""
        span: List[Token] = []
        max_window = max(self.context_window, 4)
        for tok in tokens[start_idx : start_idx + max_window]:
            if span:
                gap_text = text[span[-1].end : tok.start]
                if re.search(r"[!?\n]", gap_text):
                    break
            if not span:
                if tok.is_capitalized or tok.is_all_caps:
                    span.append(tok)
                else:
                    break
                continue
            if tok.is_number:
                break
            if tok.is_capitalized or tok.is_all_caps or tok.lower.isalpha():
                span.append(tok)
            else:
                break

        # FIX: Bỏ token punct/số ở cuối span
        while span and (span[-1].is_punct or span[-1].is_number):
            span.pop()

        return span

    def _collect_phrase_forward(
        self, tokens: List[Token], start_idx: int
    ) -> List[Token]:
        """Thu thập chuỗi token liên tiếp (kể cả chữ thường) sau indicator."""
        span: List[Token] = []
        for tok in tokens[start_idx : start_idx + self.context_window]:
            if tok.is_number:
                break
            span.append(tok)
        return span

    def _collect_person_forward(
        self, tokens: List[Token], start_idx: int
    ) -> List[Token]:
        """
        Thu thập tên người sau indicator.

        Token đầu tiên BẮT BUỘC phải viết hoa (tên người luôn viết hoa chữ cái đầu).
        Các token tiếp theo có thể là chữ thường nếu nằm trong surname/name_parts.
        """
        stop_tokens = {
            "ấy",
            "đó",
            "này",
            "kia",
            "ta",
            "tôi",
            "mình",
            "anh",
            "chị",
            "em",
            "nhận",
            "được",
            "đến",
            "từ",
            "tại",
            "và",
            "rằng",
            "giám",
            "công",
        }
        span: List[Token] = []
        for tok in tokens[start_idx : start_idx + self.context_window]:
            if tok.is_number:
                break
            tok_lower = tok.lower
            if tok_lower in stop_tokens:
                break
            if not span:
                # Token đầu PHẢI viết hoa — loại bỏ chữ thường ở vị trí đầu
                if tok.is_capitalized or tok.is_all_caps:
                    span.append(tok)
                    continue
                break  # Không viết hoa → không phải tên người

            if tok.is_capitalized or tok.is_all_caps:
                span.append(tok)
                continue

            if (
                tok_lower in self.surnames
                or tok_lower in self.name_parts
                or tok_lower in self.names
            ):
                span.append(tok)
                continue
            break
        return span

    # Các indicator 1-token dễ gây false positive khi đứng độc lập
    # Chỉ cho phép trigger nếu indicator này KHÔNG nằm trong blacklist đơn lẻ
    _SINGLE_TOKEN_ORG_BLACKLIST = frozenset(
        {
            "bộ",
            "ban",
            "ngành",
            "vụ",
            "sở",
            "cục",
            "hội",
            "đoàn",
            "đảng",
            "báo",
            "đài",
            "trường",
            "viện",
            "quỹ",
        }
    )
    _SINGLE_TOKEN_LOC_BLACKLIST = frozenset(
        {
            "tại",
            "ở",
            "số",
            "km",
            "miền",
            "vùng",
            "châu",
        }
    )

    def _match_indicator_forward(
        self,
        tokens: List[Token],
        start_idx: int,
        indicators: List[str],
        label: str = "",
    ) -> int:
        """
        Trả về độ dài indicator (theo token) nếu khớp từ vị trí start_idx.

        Các indicator 1-token dễ ambiguous (bộ, tại, ở...) bị chặn cho
        ORGANIZATION và LOCATION để tránh false positive.
        """
        best_len = 0
        for indicator in indicators:
            parts = indicator.split()
            end_idx = start_idx + len(parts)
            if end_idx > len(tokens):
                continue
            if all(tokens[start_idx + i].lower == parts[i] for i in range(len(parts))):
                n = len(parts)
                # Chặn 1-token indicator dễ gây nhầm
                if n == 1:
                    tok_lower = parts[0]
                    if (
                        label == "ORGANIZATION"
                        and tok_lower in self._SINGLE_TOKEN_ORG_BLACKLIST
                    ):
                        continue
                    if (
                        label == "LOCATION"
                        and tok_lower in self._SINGLE_TOKEN_LOC_BLACKLIST
                    ):
                        continue
                if n > best_len:
                    best_len = n
        return best_len

    def _match_indicator_backward(
        self, tokens: List[Token], end_idx: int, indicators: List[str]
    ) -> int:
        """Trả về độ dài indicator (theo token) nếu khớp kết thúc tại end_idx."""
        best_len = 0
        for indicator in indicators:
            parts = indicator.split()
            start_idx = end_idx - len(parts) + 1
            if start_idx < 0:
                continue
            if all(tokens[start_idx + i].lower == parts[i] for i in range(len(parts))):
                if len(parts) > best_len:
                    best_len = len(parts)
        return best_len

    def _collect_capitalized_backward(
        self, tokens: List[Token], end_idx: int
    ) -> List[Token]:
        """
        Thu thập chuỗi token viết hoa liên tiếp ngược từ vị trí end_idx trở về.

        Dùng window lớn hơn (tối thiểu 5) để bắt được tên dài như "Đỗ Anh Khoa".
        Reset span nếu gặp token không viết hoa (tên người luôn viết hoa toàn bộ).
        """
        max_back = max(self.context_window, 5)
        span: List[Token] = []
        lo = max(0, end_idx - max_back + 1)
        for tok in tokens[lo : end_idx + 1]:
            if tok.is_capitalized or tok.is_all_caps:
                span.append(tok)
            else:
                span = []  # reset nếu bị ngắt bởi token thường
        return span

    @staticmethod
    def _overlaps_any(start: int, end: int, used: List[Tuple[int, int]]) -> bool:
        return any(not (end <= s or start >= e) for s, e in used)

    # ── Bước 4: Conflict Resolution ──────────────────────────────────────────

    def _resolve_conflicts(self, entities: List[Entity], text: str) -> List[Entity]:
        """
        Giải quyết xung đột giữa các entity chồng lấp nhau.

        Chiến lược (theo thứ tự ưu tiên):
        1. Ưu tiên entity DÀI HƠN (Longest Match).
        2. Nếu bằng độ dài, ưu tiên theo nguồn: dict > regex > context.
        3. Nếu vẫn bằng, ưu tiên entity bắt đầu SỚM HƠN.
        """
        if not entities:
            return []

        SOURCE_PRIORITY = {"dict": 0, "regex": 1, "context": 2}

        entities.sort(
            key=lambda e: (
                e.start,
                -(e.end - e.start),
                SOURCE_PRIORITY.get(e.source, 9),
            )
        )

        result: List[Entity] = []
        last_end = -1

        for ent in entities:
            if ent.start >= last_end:
                result.append(ent)
                last_end = ent.end

        result.sort(key=lambda e: e.start)
        return result

    # ── Xuất kết quả ─────────────────────────────────────────────────────────

    def extract_to_json(self, text: str, indent: int = 2) -> str:
        """Trích xuất và trả về chuỗi JSON."""
        entities = self.extract(text)
        return json.dumps(
            [e.to_dict() for e in entities],
            ensure_ascii=False,
            indent=indent,
        )

    def extract_to_file(self, input_path: str, output_path: str) -> int:
        """
        Đọc file văn bản, trích xuất thực thể, ghi kết quả ra file JSON.

        Returns:
            Số thực thể tìm được.
        """
        with open(input_path, encoding="utf-8") as f:
            text = f.read()

        entities = self.extract(text)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(
                [e.to_dict() for e in entities],
                f,
                ensure_ascii=False,
                indent=2,
            )
        return len(entities)

    # ── Debug helpers ────────────────────────────────────────────────────────

    def show_tokens(self, text: str) -> None:
        """In danh sách token để debug."""
        tokens = self.tokenizer.tokenize(text)
        for t in tokens:
            flags = []
            if t.is_capitalized:
                flags.append("CAP")
            if t.is_all_caps:
                flags.append("ALLCAPS")
            if t.is_number:
                flags.append("NUM")
            if t.is_punct:
                flags.append("PUNCT")
            print(f"  [{t.start}:{t.end}] {t.text!r:20s} {', '.join(flags)}")

    def __repr__(self) -> str:
        return (
            f"NEREngine("
            f"patterns={len(self.ac)}, "
            f"context_rules={self.use_context_rules})"
        )
