"""Teste automatizado: garante que o modelo atenda aos requisitos mínimos de desempenho.

Se o arquivo do modelo for substituído por outro com desempenho pior, o teste falha
e impede a implantação. O caminho do modelo pode ser trocado com a variável MODEL_PATH.
"""
from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score

from app import FIELDS, MODEL_PATH, load_model

TEST_DATA = Path(__file__).parent / "data" / "conjunto_teste.csv"

# Requisitos de desempenho definidos para o projeto (conjunto de teste).
MIN_ACCURACY = 0.85
MIN_F1 = 0.85


@pytest.fixture(scope="module")
def model():
    return load_model(MODEL_PATH)


@pytest.fixture(scope="module")
def test_set():
    data = pd.read_csv(TEST_DATA)
    return data[list(FIELDS)], data["good_sleep"]


def test_model_file_exists():
    assert Path(MODEL_PATH).exists(), f"Modelo não encontrado em {MODEL_PATH}"


def test_predictions_are_binary(model, test_set):
    X, _ = test_set
    assert set(model.predict(X)) <= {0, 1}


def test_accuracy_meets_requirement(model, test_set):
    X, y = test_set
    accuracy = accuracy_score(y, model.predict(X))
    assert accuracy >= MIN_ACCURACY, f"Acurácia {accuracy:.3f} abaixo do mínimo {MIN_ACCURACY}"


def test_f1_meets_requirement(model, test_set):
    X, y = test_set
    f1 = f1_score(y, model.predict(X))
    assert f1 >= MIN_F1, f"F1 {f1:.3f} abaixo do mínimo {MIN_F1}"
