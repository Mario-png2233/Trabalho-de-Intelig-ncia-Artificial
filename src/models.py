"""
Definição e treinamento dos modelos de classificação.

- MLPClassifier: Rede Neural Multicamadas (objetivo principal do trabalho).
- LogisticRegression: Baseline tradicional para comparação (H2 do artigo).
"""
import joblib
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight

from src.config import (
    LOGISTIC_MODEL_PATH,
    MLP_ACTIVATION,
    MLP_HIDDEN_LAYERS,
    MLP_LEARNING_RATE_INIT,
    MLP_MAX_ITER,
    MLP_MODEL_PATH,
    RANDOM_STATE,
)


def build_mlp(**overrides) -> MLPClassifier:
    """
    Constrói a MLP conforme especificação do trabalho acadêmico.

    O Scikit-learn implementa backpropagation internamente via solver 'adam'.
    sample_weight balanceado dá mais peso à classe inadimplente (minoritária).
    """
    params = {
        "hidden_layer_sizes": MLP_HIDDEN_LAYERS,
        "activation": MLP_ACTIVATION,
        "solver": "adam",
        "max_iter": MLP_MAX_ITER,
        "learning_rate_init": MLP_LEARNING_RATE_INIT,
        "random_state": RANDOM_STATE,
        "early_stopping": True,
        "validation_fraction": 0.15,
        "n_iter_no_change": 25,
    }
    params.update(overrides)
    return MLPClassifier(**params)


def build_logistic_baseline() -> LogisticRegression:
    """
    Modelo baseline de regressão logística para comparação de desempenho.

    class_weight='balanced' compensa o desbalanceamento entre adimplentes e inadimplentes.
    """
    return LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE,
        class_weight="balanced",
    )


def train_mlp(X_train, y_train) -> MLPClassifier:
    """Treina a rede neural com pesos balanceados por classe."""
    model = build_mlp()
    weights = compute_sample_weight("balanced", y_train)
    model.fit(X_train, y_train, sample_weight=weights)
    return model


def train_logistic(X_train, y_train) -> LogisticRegression:
    """Treina o baseline de regressão logística."""
    model = build_logistic_baseline()
    model.fit(X_train, y_train)
    return model


def save_model(model, path: Path) -> None:
    """Serializa modelo treinado com joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path):
    """Carrega modelo salvo do disco."""
    return joblib.load(path)


def train_and_save_all(X_train, y_train) -> tuple[MLPClassifier, LogisticRegression]:
    """
    Pipeline básico: treina MLP e baseline, persiste ambos em models/.
    Usado quando o tuning avançado não é executado.
    """
    mlp = train_mlp(X_train, y_train)
    logistic = train_logistic(X_train, y_train)

    save_model(mlp, MLP_MODEL_PATH)
    save_model(logistic, LOGISTIC_MODEL_PATH)

    return mlp, logistic
