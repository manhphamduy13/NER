# Evaluation utilities: Precision, Recall, F1-score

from typing import Any, Dict, Iterable, Set, Tuple


def entity_to_dict(entity: Any) -> dict:
    if isinstance(entity, dict):
        return entity

    if hasattr(entity, "to_dict"):
        return entity.to_dict()

    return {
        "word": getattr(entity, "word"),
        "label": getattr(entity, "label"),
        "start": getattr(entity, "start"),
        "end": getattr(entity, "end"),
    }


def normalize_entity(entity: Any) -> Tuple[str, str, int, int]:
    e = entity_to_dict(entity)

    return (
        str(e["word"]).strip().lower(),
        str(e["label"]).strip().upper(),
        int(e["start"]),
        int(e["end"]),
    )


def evaluate_entities(predicted: Iterable[Any], expected: Iterable[Any]) -> Dict[str, float]:
    predicted_set: Set[Tuple[str, str, int, int]] = {
        normalize_entity(e) for e in predicted
    }

    expected_set: Set[Tuple[str, str, int, int]] = {
        normalize_entity(e) for e in expected
    }

    true_positive = len(predicted_set & expected_set)
    false_positive = len(predicted_set - expected_set)
    false_negative = len(expected_set - predicted_set)

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive > 0
        else 0.0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# Backward-compatible name
evaluate = evaluate_entities