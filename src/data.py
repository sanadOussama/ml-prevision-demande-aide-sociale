"""Génération de données synthétiques de communes fictives."""

from __future__ import annotations

import math
import random

FEATURES = [
    "population",
    "taux_chomage",
    "revenu_median",
    "distance_services_km",
    "taux_scolarisation",
    "part_personnes_agees",
]


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def generate_communes(n: int = 1200, seed: int = 42) -> list[dict[str, float]]:
    """Crée des communes fictives et une cible binaire demande_elevee."""
    rng = random.Random(seed)
    rows: list[dict[str, float]] = []

    for _ in range(n):
        population = rng.randint(2_000, 180_000)
        taux_chomage = min(35.0, max(3.0, rng.gauss(14.0, 5.0)))
        revenu_median = min(12_000.0, max(1_800.0, rng.gauss(5_200.0, 1_700.0)))
        distance_services = min(80.0, max(0.5, rng.gauss(18.0, 14.0)))
        taux_scolarisation = min(99.0, max(45.0, rng.gauss(82.0, 11.0)))
        part_personnes_agees = min(32.0, max(4.0, rng.gauss(14.0, 5.0)))

        # Score latent : plus il est élevé, plus la demande a de chances d'être forte.
        score = (
            2.4
            + 0.17 * taux_chomage
            - 0.00055 * revenu_median
            + 0.04 * distance_services
            - 0.055 * taux_scolarisation
            + 0.11 * part_personnes_agees
            + rng.gauss(0.0, 0.35)
        )
        probability = sigmoid(score)

        rows.append(
            {
                "population": float(population),
                "taux_chomage": taux_chomage,
                "revenu_median": revenu_median,
                "distance_services_km": distance_services,
                "taux_scolarisation": taux_scolarisation,
                "part_personnes_agees": part_personnes_agees,
                "demande_elevee": 1.0 if rng.random() < probability else 0.0,
            }
        )

    return rows


def split_rows(
    rows: list[dict[str, float]], test_ratio: float = 0.25, seed: int = 7
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    shuffled = rows[:]
    random.Random(seed).shuffle(shuffled)
    test_size = int(len(shuffled) * test_ratio)
    return shuffled[test_size:], shuffled[:test_size]


def to_xy(rows: list[dict[str, float]]) -> tuple[list[list[float]], list[int]]:
    x = [[row[name] for name in FEATURES] for row in rows]
    y = [int(row["demande_elevee"]) for row in rows]
    return x, y
