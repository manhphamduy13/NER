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
        r")\b"
    ),
    "TIME": (
        r"(?<![\d.,])"
        r"(?:[01]?\d|2[0-3])\s*(?::|h|giờ|g|\.)(?:\s*[0-5]\d(?:(?:\s*(?:phút|p))|(?:\'))?)?"
        r"(?:\s*(?:am|pm|sáng|trưa|chiều|tối|đêm))?"
        r"(?![\d])"
    ),
}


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

        # Thêm các tập hợp cho nhận diện tên động
        self.surnames = set()
        self.name_parts = set()
        self.names = set()
        if dict_dir:
            self._load_person_name_dicts(dict_dir)

    def _load_person_name_dicts(self, dict_dir: str):
        """Load surname, name part, and name dictionaries for dynamic person name recognition."""

        def load_file(filename):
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
        # Tên riêng lấy từ persons.txt (lấy từ cuối cùng của mỗi dòng)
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

        # Load context rules từ module rules/context_rules.py nếu có
        self._prefix_indicators: Dict[str, List[str]] = {}
        self._suffix_indicators: Dict[str, List[str]] = {}
        self._load_context_rules()

        # Tự động load từ điển nếu chỉ định thư mục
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

                    # Nếu là LOCATION và có tiền tố "tỉnh", thêm biến thể không tiền tố
                    if entity_type == "LOCATION" and entry.lower().startswith("tỉnh "):
                        variant = entry[5:].strip()
                        if variant:
                            try:
                                self.ac.add_pattern(variant, value=entity_type)
                                count += 1
                            except ValueError:
                                pass
        self.ac._built = False  # Cần rebuild sau khi thêm patterns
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
            from context_rules import PREFIX_INDICATORS, SUFFIX_INDICATORS  # type: ignore

            self._prefix_indicators = {
                k: [unicodedata.normalize("NFC", v.lower()) for v in vs]
                for k, vs in PREFIX_INDICATORS.items()
            }
            self._suffix_indicators = {
                k: [unicodedata.normalize("NFC", v.lower()) for v in vs]
                for k, vs in SUFFIX_INDICATORS.items()
            }
        except ImportError:
            pass  # Chạy được dù không có context_rules.py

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

        # Bước 0: Normalize
        norm_text = unicodedata.normalize("NFC", text)

        # Bước 1: Regex patterns (PHONE, EMAIL, DATE, TIME)
        entities: List[Entity] = self._apply_regex(norm_text)

        # Bước 2: Dictionary (Aho-Corasick)
        entities += self._apply_dictionary(norm_text)

        # Bước 2b: Dynamic person name recognition
        entities += self._apply_dynamic_person(norm_text)

        # Bước 3: Context rules
        if self.use_context_rules:
            entities += self._apply_context_rules(norm_text)

        # Bước 4: Conflict resolution → trả về danh sách sạch
        return self._resolve_conflicts(entities, norm_text)

    def _apply_dynamic_person(self, text: str) -> List[Entity]:
        """Nhận diện tên người động bằng cách ghép họ, tên lót, tên từ dictionary."""
        tokens = self.tokenizer.tokenize(text)
        # Lọc bỏ whitespace và punct để dễ duyệt, nhưng giữ index gốc
        content_tokens = [t for t in tokens if not t.is_whitespace and not t.is_punct]
        results = []
        n = len(content_tokens)
        i = 0
        while i < n:
            # Tìm chuỗi token viết hoa liên tiếp
            if content_tokens[i].is_capitalized or content_tokens[i].is_all_caps:
                j = i
                while j < n and (
                    content_tokens[j].is_capitalized or content_tokens[j].is_all_caps
                ):
                    j += 1
                group = content_tokens[i:j]
                # Thử mọi cách tách group thành [họ]+[tên lót]*[tên]
                for split1 in range(1, len(group) + 1):
                    for split2 in range(split1, len(group)):
                        # [0:split1] là họ, [split1:split2] là tên lót, [split2:] là tên
                        surname_tokens = [t.lower for t in group[:split1]]
                        middle_tokens = [t.lower for t in group[split1:split2]]
                        given_tokens = [t.lower for t in group[split2:]]

                        if not surname_tokens or not given_tokens:
                            continue

                        surname_ok = all(
                            token in self.surnames for token in surname_tokens
                        )
                        middle_ok = not middle_tokens or all(
                            token in self.name_parts for token in middle_tokens
                        )
                        given_ok = all(
                            token in self.names or token in self.name_parts
                            for token in given_tokens
                        )

                        if surname_ok and middle_ok and given_ok:
                            span_start = group[0].start
                            span_end = group[-1].end
                            span_text = text[span_start:span_end]
                            # Chuẩn hóa tên in ra: viết hoa chữ cái đầu mỗi từ
                            pretty_name = " ".join(
                                w.capitalize() for w in span_text.split()
                            )
                            results.append(
                                Entity(
                                    word=pretty_name,
                                    label="PERSON",
                                    start=span_start,
                                    end=span_end,
                                    source="dynamic",
                                    score=0.9,
                                )
                            )
                i = j
            else:
                i += 1
        return results if results is not None else []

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
        return results if results is not None else []

    # ── Bước 2: Dictionary ───────────────────────────────────────────────────

    def _apply_dictionary(self, text: str) -> List[Entity]:
        """
        Quét text bằng Aho-Corasick, áp dụng Longest Match.
        Aho-Corasick tìm kiếm trên text đã lowercase, nhưng ta lấy span gốc từ text.
        """
        self.ac.build()
        # AC search trên text gốc (AC tự normalize/lowercase bên trong)
        raw_matches = self.ac.search(text)

        entities: List[Entity] = []
        for start, end, _pat, label in raw_matches:
            word = text[start:end]
            if len(word.strip()) >= self.min_entity_length:
                if start > 0 and text[start - 1].isalnum():
                    continue
                if end < len(text) and text[end].isalnum():
                    continue
                word_lower = unicodedata.normalize("NFC", word).lower()
                if label == "LOCATION" and word_lower == "anh":
                    prefix_text = unicodedata.normalize("NFC", text[:start]).lower()
                    if not re.search(r"(nước|vương quốc)\s*$", prefix_text):
                        continue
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
        return entities if entities is not None else []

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
        # Lọc bỏ whitespace và punct để dễ duyệt, nhưng giữ index gốc
        content_tokens = [t for t in tokens if not t.is_whitespace and not t.is_punct]

        results: List[Entity] = []
        used_ranges: List[Tuple[int, int]] = []

        for i, tok in enumerate(content_tokens):
            tok_lower = tok.lower

            # ── Prefix: tok là indicator, cụm chữ hoa đứng SAU ──
            for label, indicators in self._prefix_indicators.items():
                if tok_lower in indicators:
                    cap_span = self._collect_capitalized_forward(content_tokens, i + 1)
                    if cap_span:
                        span_start = cap_span[0].start
                        span_end = cap_span[-1].end
                        span_text = text[span_start:span_end]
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
                    break  # Không cần kiểm tra label khác cho token này

            # ── Suffix: tok là indicator, cụm chữ hoa đứng TRƯỚC ──
            for label, indicators in self._suffix_indicators.items():
                if tok_lower in indicators:
                    cap_span = self._collect_capitalized_backward(content_tokens, i - 1)
                    if cap_span:
                        span_start = cap_span[0].start
                        span_end = cap_span[-1].end
                        span_text = text[span_start:span_end]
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

        return results if results is not None else []

    def _collect_capitalized_forward(
        self, tokens: List[Token], start_idx: int
    ) -> List[Token]:
        """Thu thập chuỗi token viết hoa liên tiếp từ vị trí start_idx trở đi."""
        span: List[Token] = []
        for tok in tokens[start_idx : start_idx + self.context_window]:
            if tok.is_capitalized or tok.is_all_caps:
                span.append(tok)
            else:
                break
        return span

    def _collect_capitalized_backward(
        self, tokens: List[Token], end_idx: int
    ) -> List[Token]:
        """Thu thập chuỗi token viết hoa liên tiếp ngược từ vị trí end_idx trở về."""
        span: List[Token] = []
        lo = max(0, end_idx - self.context_window + 1)
        for tok in tokens[lo : end_idx + 1]:
            if tok.is_capitalized or tok.is_all_caps:
                span.append(tok)
            else:
                span = []  # reset nếu bị ngắt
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

        # Sắp xếp: bắt đầu sớm → dài hơn → nguồn ưu tiên cao hơn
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

        # Sắp xếp kết quả cuối theo thứ tự xuất hiện
        result.sort(key=lambda e: e.start)
        return result if result is not None else []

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
