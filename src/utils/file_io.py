# Read/Write .txt file
# Read/write TXT and JSON files for NER pipeline

import json
from pathlib import Path
from typing import Any, Iterable, List


def ensure_parent_dir(path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def read_text_file(path: str) -> str:
    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    return file_path.read_text(encoding="utf-8")


def write_text_file(text: str, path: str) -> None:
    ensure_parent_dir(path)
    Path(path).write_text(text, encoding="utf-8")


def read_json_file(path: str) -> Any:
    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with file_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json_file(data: Any, path: str, indent: int = 2) -> None:
    ensure_parent_dir(path)

    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def entity_to_dict(entity: Any) -> dict:
    """
    Convert Entity object or dict to normal dictionary.
    Compatible with NEREngine Entity.to_dict().
    """
    if isinstance(entity, dict):
        return entity

    if hasattr(entity, "to_dict"):
        return entity.to_dict()

    return {
        "word": getattr(entity, "word"),
        "label": getattr(entity, "label"),
        "start": getattr(entity, "start"),
        "end": getattr(entity, "end"),
        "source": getattr(entity, "source", ""),
        "score": getattr(entity, "score", 1.0),
    }


def entities_to_dicts(entities: Iterable[Any]) -> List[dict]:
    return [entity_to_dict(entity) for entity in entities]