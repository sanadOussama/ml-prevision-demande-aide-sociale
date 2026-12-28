"""Entraîne le modèle et affiche des indicateurs simples."""

from __future__ import annotations

import json
from pathlib import Path

from data import FEATURES, generate_communes, split_rows, to_xy
from model import LogisticRegression


def metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float | int]:
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)
    return {
        "exactitude": (tp + tn) / len(y_true),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "rappel": tp / (tp + fn) if tp + fn else 0.0,
        "vrais_positifs": tp,
        "vrais_negatifs": tn,
        "faux_positifs": fp,
        "faux_negatifs": fn,
    }


def main() -> None:
    rows = generate_communes()
    train_rows, test_rows = split_rows(rows)
    x_train, y_train = to_xy(train_rows)
    x_test, y_test = to_xy(test_rows)

    model = LogisticRegression().fit(x_train, y_train)
    result = metrics(y_test, model.predict(x_test))

    print("Résultats sur les communes de test (données synthétiques)")
    print(f"Exactitude : {result['exactitude']:.1%}")
    print(f"Précision  : {result['precision']:.1%}")
    print(f"Rappel     : {result['rappel']:.1%}")
    print(
        "Matrice de confusion : "
        f"VP={result['vrais_positifs']}, VN={result['vrais_negatifs']}, "
        f"FP={result['faux_positifs']}, FN={result['faux_negatifs']}"
    )
    print("\nCoefficients (variables normalisées) :")
    for name, weight in sorted(
        zip(FEATURES, model.weights), key=lambda item: abs(item[1]), reverse=True
    ):
        print(f"- {name}: {weight:+.3f}")

    output = {
        "features": FEATURES,
        "means": model.means,
        "stds": model.stds,
        "weights": model.weights,
        "bias": model.bias,
        "metrics": result,
    }
    Path(__file__).with_name("model.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nModèle enregistré dans src/model.json")


if __name__ == "__main__":
    main()
