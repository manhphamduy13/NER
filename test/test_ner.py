# Test case to check accuracy
# Test cases for Pipeline, IO, Evaluation, and CLI-compatible extraction

import json
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.core.ner_engine import NEREngine
from src.utils.evaluation import evaluate_entities
from src.utils.file_io import entities_to_dicts, read_text_file, write_json_file


def test_read_input_file_exists():
    text = read_text_file("data/input/sample.txt")
    assert isinstance(text, str)
    assert len(text.strip()) > 0


def test_extract_basic_entities():
    engine = NEREngine(dict_dir="data/dictionaries")

    text = (
        "Sáng ngày 12-05-2024, ông Phạm Nhật Vượng gửi email "
        "test_ner@gmail.com và gọi số 0901234567 lúc 14h30."
    )

    results = entities_to_dicts(engine.extract(text))
    labels = {entity["label"] for entity in results}
    words = {entity["word"].lower() for entity in results}

    assert "DATE" in labels
    assert "EMAIL" in labels
    assert "PHONE" in labels
    assert "TIME" in labels
    assert any("phạm nhật vượng" in word for word in words)


def test_write_output_json(tmp_path):
    output_path = tmp_path / "result.json"

    data = [
        {
            "word": "Phạm Nhật Vượng",
            "label": "PERSON",
            "start": 0,
            "end": 15,
            "source": "test",
            "score": 1.0,
        }
    ]

    write_json_file(data, str(output_path))

    assert output_path.exists()

    with open(output_path, "r", encoding="utf-8") as f:
        loaded = json.load(f)

    assert loaded[0]["word"] == "Phạm Nhật Vượng"
    assert loaded[0]["label"] == "PERSON"


def test_evaluation_metrics():
    predicted = [
        {"word": "Phạm Nhật Vượng", "label": "PERSON", "start": 0, "end": 15},
        {"word": "Hà Nội", "label": "LOCATION", "start": 20, "end": 26},
    ]

    expected = [
        {"word": "Phạm Nhật Vượng", "label": "PERSON", "start": 0, "end": 15},
        {"word": "Vingroup", "label": "ORGANIZATION", "start": 30, "end": 38},
    ]

    metrics = evaluate_entities(predicted, expected)

    assert metrics["true_positive"] == 1
    assert metrics["false_positive"] == 1
    assert metrics["false_negative"] == 1
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5


def test_sample_to_output_file():
    input_path = "data/input/sample.txt"
    output_path = "data/output/result.json"

    engine = NEREngine(dict_dir="data/dictionaries")
    results = entities_to_dicts(engine.extract(read_text_file(input_path)))

    write_json_file(results, output_path)

    assert os.path.exists(output_path)
    assert isinstance(results, list)