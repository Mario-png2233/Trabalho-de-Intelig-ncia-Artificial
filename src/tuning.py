"""
Otimização avançada dos modelos (hyperparameter tuning).

Utiliza RandomizedSearchCV com validação cruzada estratificada para encontrar
a melhor arquitetura da MLP, regularização e taxa de aprendizado.

Também otimiza o limiar de decisão — importante em inadimplência, pois o
custo de não detectar um inadimplente (FN) é maior que um falso alarme (FP).
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_predict
from sklearn.neural_network import MLPClassifier

from src.config import (
    LOGISTIC_MODEL_PATH,
    MLP_MAX_ITER,
    MLP_MODEL_PATH,
    RANDOM_STATE,
    THRESHOLD_PATH,
    TUNING_CV_FOLDS,
    TUNING_N_ITER_LOGISTIC,
    TUNING_N_ITER_MLP,
    TUNING_REFINE_GRID,
    TUNING_REPORT_PATH,
    TUNING_SCORING,
)


def _build_mlp_search_space() -> dict:
    """Espaço de busca dos hiperparâmetros da rede neural."""
    return {
        "hidden_layer_sizes": [
            (32,),
            (64,),
            (64, 32),
            (96, 48),
            (128, 64),
            (128, 64, 32),
            (96, 48, 24),
        ],
        "activation": ["relu", "tanh"],
        "alpha": [0.00001, 0.0001, 0.001, 0.01, 0.1],
        "learning_rate_init": [0.0003, 0.0005, 0.001, 0.003, 0.005],
        "batch_size": [16, 32, 64, 128],
        "learning_rate": ["constant", "adaptive"],
    }


def _build_logistic_search_space() -> dict:
    """Espaço de busca do baseline de regressão logística."""
    return {
        "C": [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
        "penalty": ["l2"],
        "solver": ["lbfgs", "saga"],
        "class_weight": [None, "balanced"],
    }


def tune_mlp(X_train, y_train) -> tuple[MLPClassifier, dict]:
    """
    Busca aleatória de hiperparâmetros da MLP com validação cruzada.

    class_weight='balanced' penaliza mais erros na classe inadimplente (minoritária).
    """
    print("      -> Iniciando RandomizedSearchCV para MLP...")
    print(f"        Combinações: {TUNING_N_ITER_MLP} | CV: {TUNING_CV_FOLDS}-fold | Métrica: F1")

    base = MLPClassifier(
        solver="adam",
        max_iter=MLP_MAX_ITER,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=25,
        random_state=RANDOM_STATE,
    )

    sample_weight = compute_sample_weight("balanced", y_train)

    search = RandomizedSearchCV(
        estimator=base,
        param_distributions=_build_mlp_search_space(),
        n_iter=TUNING_N_ITER_MLP,
        cv=TUNING_CV_FOLDS,
        scoring=TUNING_SCORING,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=1,
        refit=True,
    )

    t0 = time.time()
    search.fit(X_train, y_train, sample_weight=sample_weight)
    elapsed = time.time() - t0

    best = search.best_estimator_
    info = {
        "melhores_parametros": {k: str(v) for k, v in search.best_params_.items()},
        "melhor_f1_cv": float(search.best_score_),
        "tempo_segundos": round(elapsed, 1),
        "total_combinacoes_testadas": TUNING_N_ITER_MLP * TUNING_CV_FOLDS,
    }

    print(f"        Melhor F1 (CV): {search.best_score_:.4f} | Tempo: {elapsed:.1f}s")
    print(f"        Parametros: {search.best_params_}")

    return search.best_estimator_, info


def refine_mlp(X_train, y_train, best_params: dict) -> tuple[MLPClassifier, dict]:
    """
    Segunda passada: GridSearch fino em torno dos melhores hiperparâmetros encontrados.
    Refina arquitetura, regularização e taxa de aprendizado.
    """
    print("      -> Refinamento fino (GridSearchCV) em torno dos melhores parametros...")

    # Extrai arquitetura base dos melhores params
    best_layers = eval(best_params.get("hidden_layer_sizes", "(96, 48, 24)"))
    best_alpha = float(best_params.get("alpha", 0.01))
    best_lr = float(best_params.get("learning_rate_init", 0.003))

    param_grid = {
        "hidden_layer_sizes": [
            best_layers,
            best_layers + (16,) if len(best_layers) < 4 else best_layers,
            best_layers[:-1] if len(best_layers) > 1 else best_layers,
        ],
        "alpha": [best_alpha / 2, best_alpha, best_alpha * 2],
        "learning_rate_init": [best_lr / 2, best_lr, best_lr * 1.5],
        "batch_size": [16, 32, 64],
        "activation": [best_params.get("activation", "relu")],
        "learning_rate": [best_params.get("learning_rate", "adaptive")],
    }

    base = MLPClassifier(
        solver="adam",
        max_iter=MLP_MAX_ITER,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=25,
        random_state=RANDOM_STATE,
    )

    sample_weight = compute_sample_weight("balanced", y_train)

    search = GridSearchCV(
        estimator=base,
        param_grid=param_grid,
        cv=TUNING_CV_FOLDS,
        scoring=TUNING_SCORING,
        n_jobs=-1,
        verbose=1,
        refit=True,
    )

    t0 = time.time()
    search.fit(X_train, y_train, sample_weight=sample_weight)
    elapsed = time.time() - t0

    info = {
        "melhores_parametros": {k: str(v) for k, v in search.best_params_.items()},
        "melhor_f1_cv": float(search.best_score_),
        "tempo_segundos": round(elapsed, 1),
        "combinacoes_testadas": len(search.cv_results_["params"]),
    }

    print(f"        Refinamento F1 (CV): {search.best_score_:.4f} | Tempo: {elapsed:.1f}s")

    return search.best_estimator_, info


def tune_logistic(X_train, y_train) -> tuple[LogisticRegression, dict]:
    """Busca hiperparâmetros do baseline para comparação justa."""
    print("      -> Iniciando RandomizedSearchCV para Regressao Logistica...")

    base = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)

    search = RandomizedSearchCV(
        estimator=base,
        param_distributions=_build_logistic_search_space(),
        n_iter=TUNING_N_ITER_LOGISTIC,
        cv=TUNING_CV_FOLDS,
        scoring=TUNING_SCORING,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=0,
        refit=True,
    )

    t0 = time.time()
    search.fit(X_train, y_train)
    elapsed = time.time() - t0

    info = {
        "melhores_parametros": {k: str(v) for k, v in search.best_params_.items()},
        "melhor_f1_cv": float(search.best_score_),
        "tempo_segundos": round(elapsed, 1),
    }

    print(f"        Melhor F1 (CV): {search.best_score_:.4f} | Tempo: {elapsed:.1f}s")

    return search.best_estimator_, info


def optimize_decision_threshold(
    model, X_train, y_train, cv_folds: int = TUNING_CV_FOLDS
) -> tuple[float, dict]:
    """
    Encontra o limiar de probabilidade que maximiza F1 no treino (CV).

    Por padrão sklearn usa limiar 0.5; para inadimplência, limiares menores
    tendem a aumentar recall (detectar mais inadimplentes reais).
    """
    print("      -> Otimizando limiar de decisao (threshold)...")

    probas = cross_val_predict(
        model, X_train, y_train, cv=cv_folds, method="predict_proba", n_jobs=-1
    )[:, 1]

    thresholds = np.arange(0.25, 0.75, 0.01)
    best_threshold = 0.5
    best_f1 = 0.0

    for t in thresholds:
        preds = (probas >= t).astype(int)
        score = f1_score(y_train, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = float(t)

    info = {
        "limiar_otimo": best_threshold,
        "f1_cv_com_limiar": float(best_f1),
        "limiar_padrao_sklearn": 0.5,
    }

    print(f"        Limiar ótimo: {best_threshold:.2f} (F1 CV: {best_f1:.4f})")

    THRESHOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    THRESHOLD_PATH.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    return best_threshold, info


def predict_with_threshold(model, X, threshold: float = 0.5) -> np.ndarray:
    """Classifica usando limiar customizado em vez do padrão 0.5."""
    probas = model.predict_proba(X)[:, 1]
    return (probas >= threshold).astype(int)


def run_full_tuning(
    X_train, y_train
) -> tuple[MLPClassifier, LogisticRegression, float, dict]:
    """
    Pipeline completo de otimização: MLP + baseline + limiar de decisão.
    """
    print("\n" + "-" * 60)
    print("  FASE DE OTIMIZAÇÃO AVANÇADA (pode levar 10-20 minutos)")
    print("-" * 60)

    t_total = time.time()

    mlp, mlp_info = tune_mlp(X_train, y_train)

    if TUNING_REFINE_GRID:
        mlp, refine_info = refine_mlp(X_train, y_train, mlp_info["melhores_parametros"])
        mlp_info["refinamento"] = refine_info
        mlp_info["melhor_f1_cv"] = refine_info["melhor_f1_cv"]
        mlp_info["melhores_parametros"] = refine_info["melhores_parametros"]

    logistic, log_info = tune_logistic(X_train, y_train)
    threshold, threshold_info = optimize_decision_threshold(mlp, X_train, y_train)

    # Retreina MLP final com todos os dados de treino (já feito pelo refit=True)
    joblib.dump(mlp, MLP_MODEL_PATH)
    joblib.dump(logistic, LOGISTIC_MODEL_PATH)

    report = {
        "mlp": mlp_info,
        "logistic": log_info,
        "threshold": threshold_info,
        "tempo_total_otimizacao_segundos": round(time.time() - t_total, 1),
        "observacoes": [
            "sample_weight='balanced' aplicado na MLP para lidar com desbalanceamento (30% inadimplentes)",
            "F1-Score usado como métrica principal — penaliza FN e FP de forma equilibrada",
            "Limiar de decisão ajustado para maximizar detecção de inadimplentes",
        ],
    }

    TUNING_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    TUNING_REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n      Otimização concluída em {report['tempo_total_otimizacao_segundos']}s")
    print(f"      Relatório salvo em: {TUNING_REPORT_PATH}")

    return mlp, logistic, threshold, report
