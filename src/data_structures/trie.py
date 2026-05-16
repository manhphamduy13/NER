# Prefix Tree
# trie.py
# Trie (Prefix Tree) đơn giản, hiệu quả cho rule-based NER
# Hỗ trợ tốt tiếng Việt với NFC normalization

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Iterable, Tuple


@dataclass
class TrieNode:
    """A node in the Trie."""

    children: Dict[str, "TrieNode"] = field(default_factory=dict)
    is_end_of_word: bool = False
    outputs: List[str] = field(default_factory=list)


class Trie:
    """
    Trie cơ bản, tối ưu cho tiếng Việt.(NFC)
    """

    def __init__(self, lowercase: bool = True, normalize_unicode: bool = True) -> None:
        self.root = TrieNode()
        self._size = 0
        self.lowercase = lowercase
        self.normalize_unicode = normalize_unicode

    def _normalize(self, text: str) -> str:
        """Normalization mạnh cho tiếng Việt."""
        if not text:
            return ""

        text = text.strip()

        if self.normalize_unicode:
            text = unicodedata.normalize("NFC", text)  # Rất quan trọng với tiếng Việt

        if self.lowercase:
            text = text.lower()

        return text

    def insert(self, word: str) -> None:
        """Insert a word into the trie."""
        word = self._normalize(word)
        if not word:
            return

        node = self.root
        for ch in word:
            if ch not in node.children:
                node.children[ch] = TrieNode()
            node = node.children[ch]

        if not node.is_end_of_word:
            self._size += 1
            node.is_end_of_word = True

        if word not in node.outputs:
            node.outputs.append(word)

    def insert_many(self, words: Iterable[str]) -> None:
        """Insert multiple words."""
        for word in words:
            self.insert(word)

    def search(self, word: str) -> bool:
        """Kiểm tra từ có tồn tại chính xác không."""
        word = self._normalize(word)
        if not word:
            return False

        node = self.root
        for ch in word:
            if ch not in node.children:
                return False
            node = node.children[ch]
        return node.is_end_of_word

    def starts_with(self, prefix: str) -> bool:
        """Kiểm tra có từ nào bắt đầu bằng prefix không."""
        prefix = self._normalize(prefix)
        if not prefix:
            return False

        node = self.root
        for ch in prefix:
            if ch not in node.children:
                return False
            node = node.children[ch]
        return True

    def longest_prefix_of(self, text: str) -> str:
        """
        Trả về prefix dài nhất là một từ hợp lệ trong Trie.
        Rất hữu ích cho NER (longest match).
        """
        text = self._normalize(text)
        node = self.root
        longest = ""
        current_path = ""  # Dùng để tích lũy các ký tự đã đi qua

        for ch in text:
            if ch not in node.children:
                break
            node = node.children[ch]
            current_path += ch  # Cộng dồn ký tự hiện tại
            if node.is_end_of_word:
                longest = current_path

        return longest

    def search_all_prefix_matches(self, text: str) -> List[Tuple[int, int, str]]:
        """
        Tìm tất cả các match theo kiểu prefix (dùng cho test hoặc small text).
        Khuyến nghị dùng Aho-Corasick cho text dài.
        """
        text = self._normalize(text)
        results: List[Tuple[int, int, str]] = []

        for i in range(len(text)):
            node = self.root
            j = i
            while j < len(text) and text[j] in node.children:
                node = node.children[text[j]]
                j += 1
                if node.is_end_of_word:
                    for w in node.outputs:
                        results.append((i, j, w))
        return results

    def get_words_with_prefix(self, prefix: str) -> List[str]:
        """Lấy tất cả từ bắt đầu bằng prefix."""
        prefix = self._normalize(prefix)
        node = self._find_node(prefix)
        if node is None:
            return []

        results: List[str] = []
        self._dfs_collect(node, prefix, results)
        return list(dict.fromkeys(results))  # giữ thứ tự, loại duplicate

    def _find_node(self, prefix: str) -> Optional[TrieNode]:
        """Helper: tìm node tương ứng với prefix."""
        node = self.root
        for ch in prefix:
            if ch not in node.children:
                return None
            node = node.children[ch]
        return node

    def _dfs_collect(self, node: TrieNode, current: str, results: List[str]) -> None:
        if node.is_end_of_word:
            results.extend(node.outputs if node.outputs else [current])

        for ch, child in node.children.items():
            self._dfs_collect(child, current + ch, results)

    @property
    def size(self) -> int:
        """Số lượng từ unique."""
        return self._size

    def __len__(self) -> int:
        return self._size

    def __contains__(self, word: str) -> bool:
        return self.search(word)

    def __repr__(self) -> str:
        return f"Trie(size={self._size}, lowercase={self.lowercase}, nfc=True)"
