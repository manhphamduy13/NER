# Words seperation, punctuation processing
# tokenizer.py
# Bộ tách từ (Tokenizer) cho hệ thống NER tiếng Việt
# Tách văn bản thành token, xử lý đặc thù tiếng Việt (viết hoa, dấu câu, khoảng trắng)

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class Token:
    """Đại diện cho một token trong văn bản."""

    text: str  # Nội dung gốc của token
    start: int  # Vị trí bắt đầu (byte index trong text gốc)
    end: int  # Vị trí kết thúc (không bao gồm)
    is_capitalized: bool = False  # Token có bắt đầu bằng chữ hoa không
    is_all_caps: bool = False  # Token toàn chữ hoa (VD: UNESCO, TNHH)
    is_punct: bool = False  # Token là dấu câu
    is_number: bool = False  # Token là số
    is_whitespace: bool = False  # Token là khoảng trắng (thường bị bỏ qua)

    @property
    def normalized(self) -> str:
        """Trả về text đã NFC normalize, dùng để tra từ điển."""
        return unicodedata.normalize("NFC", self.text)

    @property
    def lower(self) -> str:
        return self.normalized.lower()

    def __repr__(self) -> str:
        return f"Token({self.text!r}, {self.start}:{self.end})"


class Tokenizer:
    """
    Tokenizer đơn giản và hiệu quả cho tiếng Việt.

    Chiến lược tách từ:
    - Tách theo ranh giới từ tự nhiên: khoảng trắng, dấu câu.
    - GIỮ LẠI các token chữ hoa liên tiếp (cụm danh từ riêng).
    - Nhận diện số, email thô, URL để không cắt nhầm.
    - Gán metadata (is_capitalized, is_number, ...) cho mỗi token.

    Lưu ý: Tokenizer này KHÔNG tách âm tiết tiếng Việt (syllable splitting).
    Đầu ra là các "word-level token" phù hợp để feed vào Aho-Corasick / NER engine.
    """

    # Regex nhận diện các token đặc biệt — xử lý TRƯỚC khi tách chung
    _SPECIAL_PATTERNS = re.compile(
        r"""
        (?P<email>[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,})   # Email
        |(?P<url>https?://\S+|www\.\S+)                                  # URL
        |(?P<ellipsis>\.{2,}|…)                                          # Dấu ba chấm
        |(?P<punct>[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~""''–—])       # Dấu câu
        |(?P<number>\d+(?:[.,]\d+)*)                                     # Số (kể cả 1.000, 3,14)
        |(?P<word>[^\s!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~""''–—]+)    # Từ thông thường
        |(?P<space>\s+)                                                   # Khoảng trắng
        """,
        re.VERBOSE | re.UNICODE,
    )

    def __init__(
        self,
        keep_whitespace: bool = False,
        keep_punctuation: bool = True,
        normalize_unicode: bool = True,
    ) -> None:
        """
        Args:
            keep_whitespace:    Có giữ token khoảng trắng không (mặc định: bỏ).
            keep_punctuation:   Có giữ dấu câu không (mặc định: giữ, cần cho context rules).
            normalize_unicode:  Áp dụng NFC normalize (mặc định: bật).
        """
        self.keep_whitespace = keep_whitespace
        self.keep_punctuation = keep_punctuation
        self.normalize_unicode = normalize_unicode

    def tokenize(self, text: str) -> List[Token]:
        """
        Tách văn bản thành danh sách Token.

        Args:
            text: Văn bản đầu vào (tiếng Việt).

        Returns:
            Danh sách Token theo thứ tự xuất hiện.
        """
        if self.normalize_unicode:
            text = unicodedata.normalize("NFC", text)

        tokens: List[Token] = []

        for m in self._SPECIAL_PATTERNS.finditer(text):
            kind = m.lastgroup
            raw = m.group()
            start, end = m.start(), m.end()

            if kind == "space":
                if self.keep_whitespace:
                    tokens.append(Token(raw, start, end, is_whitespace=True))
                continue

            if kind == "punct" or kind == "ellipsis":
                if self.keep_punctuation:
                    tokens.append(Token(raw, start, end, is_punct=True))
                continue

            if kind == "number":
                tokens.append(Token(raw, start, end, is_number=True))
                continue

            # word / email / url
            tok = Token(
                text=raw,
                start=start,
                end=end,
                is_capitalized=bool(raw) and raw[0].isupper(),
                is_all_caps=raw.isupper() and len(raw) > 1,
            )
            tokens.append(tok)

        return tokens

    def get_capitalized_spans(self, tokens: List[Token]) -> List[List[Token]]:
        """
        Gom các chuỗi token viết hoa liên tiếp thành nhóm.
        Rất hữu ích để nhận diện cụm danh từ riêng chưa có trong từ điển.

        VD: ["Nguyễn", "Thanh", "Duy"] → [[Token("Nguyễn"), Token("Thanh"), Token("Duy")]]

        Args:
            tokens: Danh sách token (đã tách, không có whitespace).

        Returns:
            Danh sách các nhóm token viết hoa liên tiếp (mỗi nhóm >= 1 token).
        """
        groups: List[List[Token]] = []
        current_group: List[Token] = []

        for tok in tokens:
            if tok.is_whitespace or tok.is_punct or tok.is_number:
                if current_group:
                    groups.append(current_group)
                    current_group = []
                continue

            if tok.is_capitalized or tok.is_all_caps:
                current_group.append(tok)
            else:
                if current_group:
                    groups.append(current_group)
                    current_group = []

        if current_group:
            groups.append(current_group)

        return [g for g in groups if len(g) >= 1]

    def tokens_to_text(self, tokens: List[Token], original_text: str) -> str:
        """
        Tái tạo lại chuỗi văn bản từ danh sách token (dùng vị trí trong text gốc).

        Args:
            tokens:        Danh sách token.
            original_text: Văn bản gốc (đã NFC normalize nếu normalize_unicode=True).

        Returns:
            Chuỗi con tương ứng với span từ token đầu đến token cuối.
        """
        if not tokens:
            return ""
        return original_text[tokens[0].start : tokens[-1].end]

    def get_context_window(
        self,
        tokens: List[Token],
        index: int,
        window: int = 2,
    ) -> dict:
        """
        Lấy cửa sổ ngữ cảnh xung quanh một token (dùng cho context rules).

        Args:
            tokens: Danh sách token đầy đủ.
            index:  Vị trí token cần xem xét.
            window: Số token nhìn trước / sau.

        Returns:
            Dict với keys 'before' và 'after' (danh sách Token).
        """
        before = [
            tokens[i]
            for i in range(max(0, index - window), index)
            if not tokens[i].is_whitespace
        ]
        after = [
            tokens[i]
            for i in range(index + 1, min(len(tokens), index + window + 1))
            if not tokens[i].is_whitespace
        ]
        return {"before": before, "after": after}

    def __repr__(self) -> str:
        return (
            f"Tokenizer(keep_whitespace={self.keep_whitespace}, "
            f"keep_punctuation={self.keep_punctuation}, "
            f"normalize_unicode={self.normalize_unicode})"
        )
