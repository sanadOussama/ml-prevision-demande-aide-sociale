"""Régression logistique en Python pur, facile à expliquer."""

from __future__ import annotations

import math


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


class LogisticRegression:
    def __init__(self, learning_rate: float = 0.12, epochs: int = 900) -> None:
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.means: list[float] = []
        self.stds: list[float] = []
        self.weights: list[float] = []
        self.bias = 0.0

    def _standardize_fit(self, x: list[list[float]]) -> list[list[float]]:
        columns = list(zip(*x))
        self.means = [sum(column) / len(column) for column in columns]
        self.stds = []
        for column, mean in zip(columns, self.means):
            variance = sum((value - mean) ** 2 for value in column) / len(column)
            self.stds.append(math.sqrt(variance) or 1.0)
        return self._standardize(x)

    def _standardize(self, x: list[list[float]]) -> list[list[float]]:
        return [
            [(value - mean) / std for value, mean, std in zip(row, self.means, self.stds)]
            for row in x
        ]

    def fit(self, x: list[list[float]], y: list[int]) -> "LogisticRegression":
        standardized = self._standardize_fit(x)
        self.weights = [0.0] * len(x[0])
        self.bias = 0.0
        n = len(x)

        for _ in range(self.epochs):
            gradient_w = [0.0] * len(self.weights)
            gradient_b = 0.0

            for row, target in zip(standardized, y):
                prediction = sigmoid(
                    self.bias + sum(w * value for w, value in zip(self.weights, row))
                )
                error = prediction - target
                for index, value in enumerate(row):
                    gradient_w[index] += error * value / n
                gradient_b += error / n

            for index in range(len(self.weights)):
                self.weights[index] -= self.learning_rate * gradient_w[index]
            self.bias -= self.learning_rate * gradient_b

        return self

    def predict_proba(self, x: list[list[float]]) -> list[float]:
        standardized = self._standardize(x)
        return [
            sigmoid(self.bias + sum(w * value for w, value in zip(self.weights, row)))
            for row in standardized
        ]

    def predict(self, x: list[list[float]], threshold: float = 0.5) -> list[int]:
        return [1 if probability >= threshold else 0 for probability in self.predict_proba(x)]
