"""Exemple de prédiction pour une commune fictive."""

from __future__ import annotations

from data import FEATURES, generate_communes, split_rows, to_xy
from model import LogisticRegression


def main() -> None:
    rows = generate_communes()
    train_rows, _ = split_rows(rows)
    x_train, y_train = to_xy(train_rows)
    model = LogisticRegression().fit(x_train, y_train)

    commune = {
        "population": 45_000,
        "taux_chomage": 21.0,
        "revenu_median": 3_400.0,
        "distance_services_km": 32.0,
        "taux_scolarisation": 68.0,
        "part_personnes_agees": 19.0,
    }
    probability = model.predict_proba([[commune[name] for name in FEATURES]])[0]

    print("Commune fictive :", commune)
    print(f"Probabilité de demande élevée : {probability:.1%}")
    print("Interprétation :", "demande élevée probable" if probability >= 0.5 else "demande élevée peu probable")


if __name__ == "__main__":
    main()
