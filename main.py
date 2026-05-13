import argparse

from src.core.ner_engine import NEREngine
from src.utils.file_io import (
    entities_to_dicts,
    read_json_file,
    read_text_file,
    write_json_file,
)
from src.utils.evaluation import evaluate_entities


def build_parser():
    parser = argparse.ArgumentParser(
        description="Rule-based Vietnamese Named Entity Recognition"
    )

    parser.add_argument(
        "--input",
        default="data/input/sample.txt",
        help="Path to input TXT file",
    )

    parser.add_argument(
        "--output",
        default="data/output/result.json",
        help="Path to output JSON file",
    )

    parser.add_argument(
        "--dict-dir",
        default="data/dictionaries",
        help="Path to dictionary folder",
    )

    parser.add_argument(
        "--expected",
        default=None,
        help="Optional expected JSON file for evaluation",
    )

    parser.add_argument(
        "--metrics-output",
        default="data/output/metrics.json",
        help="Path to save evaluation metrics JSON",
    )

    parser.add_argument(
        "--no-context",
        action="store_true",
        help="Disable context rules",
    )

    return parser


def print_entities(entities):
    if not entities:
        print("No entities found.")
        return

    print("\nEntities:")
    for entity in entities:
        print(
            f"- {entity['word']} | {entity['label']} | "
            f"{entity['start']}-{entity['end']} | "
            f"source={entity.get('source', '')}"
        )


def main():
    parser = build_parser()
    args = parser.parse_args()

    text = read_text_file(args.input)

    engine = NEREngine(
        dict_dir=args.dict_dir,
        use_context_rules=not args.no_context,
    )

    raw_entities = engine.extract(text)
    entities = entities_to_dicts(raw_entities)

    write_json_file(entities, args.output)

    print("NER extraction completed.")
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Entities found: {len(entities)}")

    print_entities(entities)

    if args.expected:
        expected = read_json_file(args.expected)
        metrics = evaluate_entities(entities, expected)
        write_json_file(metrics, args.metrics_output)

        print("\nEvaluation:")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1-score:  {metrics['f1']:.4f}")
        print(f"Metrics saved to: {args.metrics_output}")


if __name__ == "__main__":
    main()