# Test case to check accuracy
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.core.ner_engine import NEREngine


def test_sample_to_output():
    input_path = os.path.join("data", "input", "sample.txt")
    output_path = os.path.join("data", "output", "result.json")
    dict_dir = os.path.join("data", "dictionaries")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    engine = NEREngine(dict_dir=dict_dir)
    num_entities = engine.extract_to_file(input_path, output_path)
    print(f"Đã xuất {num_entities} thực thể ra {output_path}")


if __name__ == "__main__":
    test_sample_to_output()
