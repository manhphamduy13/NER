# aho_corasick.py
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from collections import deque
from typing import Dict, List, Iterable, Tuple, Optional, Any


@dataclass
class ACNode:
    """Node in the Aho-Corasick automaton."""
    children: Dict[str, int] = field(default_factory=dict)
    link: int = -1              # suffix / failure link
    output_link: int = -1       # link to next output node
    output: List[int] = field(default_factory=list)


class AhoCorasick:
    """
    Aho-Corasick automaton tối ưu cho tiếng Việt.
    """

    def __init__(self, lowercase: bool = True, normalize_unicode: bool = True) -> None:
        self.nodes: List[ACNode] = [ACNode(link=0, output_link=0)]  # root = 0
        self.patterns: List[str] = []
        self.pattern_values: List[Any] = []
        self.lowercase = lowercase
        self.normalize_unicode = normalize_unicode
        self._built: bool = False

    def _normalize(self, text: str) -> str:
        """Normalization mạnh cho tiếng Việt."""
        if not text:
            return ""

        text = text.strip()

        if self.normalize_unicode:
            text = unicodedata.normalize('NFC', text)  # Quan trọng với tiếng Việt

        if self.lowercase:
            text = text.lower()

        return text

    def add_pattern(self, pattern: str, value: Any = None) -> int:
        pattern = self._normalize(pattern)
        if not pattern:
            raise ValueError("Pattern must not be empty.")

        node = 0
        for ch in pattern:
            if ch not in self.nodes[node].children:
                self.nodes[node].children[ch] = len(self.nodes)
                self.nodes.append(ACNode())
            node = self.nodes[node].children[ch]

        pattern_id = len(self.patterns)
        self.patterns.append(pattern)
        self.pattern_values.append(value)
        self.nodes[node].output.append(pattern_id)
        self._built = False
        return pattern_id

    def add_patterns(self, patterns: Iterable[str], value: Any = None) -> None:
        for pattern in patterns:
            self.add_pattern(pattern, value=value)

    def build(self) -> None:
        """Xây dựng suffix links và output links."""
        if self._built:
            return

        q: deque[int] = deque()
        root = 0

        for ch, child in self.nodes[root].children.items():
            self.nodes[child].link = root
            self.nodes[child].output_link = child if self.nodes[child].output else root
            q.append(child)

        self.nodes[root].link = root
        self.nodes[root].output_link = root

        while q:
            current = q.popleft()

            for ch, child in self.nodes[current].children.items():
                state = self.nodes[current].link
                while state != root and ch not in self.nodes[state].children:
                    state = self.nodes[state].link

                fail = self.nodes[state].children.get(ch, root)
                self.nodes[child].link = fail

                # Output link
                self.nodes[child].output_link = fail if self.nodes[fail].output else self.nodes[fail].output_link

                q.append(child)

        self._built = True

    def _ensure_built(self) -> None:
        if not self._built:
            self.build()

    def step(self, state: int, ch: str) -> int:
        root = 0
        while state != root and ch not in self.nodes[state].children:
            state = self.nodes[state].link
        return self.nodes[state].children.get(ch, root)

    def _collect_outputs(self, state: int) -> List[int]:
        """Thu thập tất cả pattern ids qua output_link."""
        results: List[int] = []
        visited = set()  # phòng trường hợp cycle (dù lý thuyết không xảy ra)
        while state != 0 and state not in visited:
            visited.add(state)
            results.extend(self.nodes[state].output)
            state = self.nodes[state].output_link
        return results

    def search(self, text: str) -> List[Tuple[int, int, str, Any]]:
        """Tìm tất cả matches (có thể overlapping)."""
        self._ensure_built()
        text = self._normalize(text)
        results: List[Tuple[int, int, str, Any]] = []
        state = 0

        for i, ch in enumerate(text):
            state = self.step(state, ch)
            for pid in self._collect_outputs(state):
                pat = self.patterns[pid]
                start = i - len(pat) + 1
                end = i + 1
                results.append((start, end, pat, self.pattern_values[pid]))

        return results

    def search_longest_match(self, text: str) -> List[Tuple[int, int, str, Any]]:
        """
        Trả về các match dài nhất tại mỗi vị trí (Longest Match Strategy).
        Rất phù hợp cho NER (tránh match con bên trong match dài).
        """
        self._ensure_built()
        text = self._normalize(text)
        matches = self.search(text)

        if not matches:
            return []

        # Sắp xếp theo start, sau đó ưu tiên end xa nhất (dài nhất)
        matches.sort(key=lambda x: (x[0], - (x[1] - x[0])))

        result = []
        last_end = -1

        for match in matches:
            start, end, _, _ = match
            if start >= last_end:          # không overlap với match trước
                result.append(match)
                last_end = end

        return result

    def search_grouped(self, text: str, by: str = "position") -> dict:
        """
        Nhóm kết quả theo position hoặc theo value (entity type).
        
        by='position' → key là start_index
        by='type'     → key là payload (entity type)
        """
        self._ensure_built()
        matches = self.search(text)
        
        grouped: dict = {}

        for start, end, pat, value in matches:
            key = start if by == "position" else value
            
            if key not in grouped:
                grouped[key] = []
            grouped[key].append((start, end, pat, value))

        # Sort trong mỗi group
        for k in grouped:
            grouped[k].sort(key=lambda x: (x[0], -(x[1]-x[0])))

        return grouped

    # Các hàm tiện ích khác
    def contains(self, pattern: str) -> bool:
        pattern = self._normalize(pattern)
        if not pattern:
            return False
        node = 0
        for ch in pattern:
            if ch not in self.nodes[node].children:
                return False
            node = self.nodes[node].children[ch]
        return bool(self.nodes[node].output)

    @property
    def size(self) -> int:
        return len(self.nodes)

    def __len__(self) -> int:
        return len(self.patterns)

    def __repr__(self) -> str:
        return f"AhoCorasick(states={len(self.nodes)}, patterns={len(self.patterns)}, lowercase={self.lowercase})"