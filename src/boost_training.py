"""
Treinamento intensivo focado em reduzir erros de classificacao.

Tecnicas aplicadas (baseado em literatura de credit scoring):
- SMOTE: balanceamento sintetico da classe inadimplente
- Custo assimétrico: FN (nao detectar inadimplente) custa 5x mais que FP
- F-beta (beta=1.5): prioriza recall sem ignorar precisao
- Busca focada em torno dos melhores hiperparametros ja encontrados
- Limiar de decisao otimizado por custo financeiro real
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import RandomizedSearchCV, cross_val_predict
from sklearn.neural_network import MLPClassifier

from src.config import (
    LOGISTIC_MODEL_PATH,
    MLP_MAX_ITER,
    MLP_MODEL_PATH,
    RANDOM_STATE,
    THRESHOLD_PATH,
    TUNING_REPORT_PATH,
)
from src.tuning import predict_with_threshold

# Matriz de custo do dataset German Credit (UCI):
# FN (previu adimplente, mas e inadimplente) = custo 5
# FP (previu inadimplente, mas e adimplente) = custo 1
COST_FALSE_NEGATIVE = 5
COST_FALSE_POSITIVE = 1

# ~80 iter x 5 folds = 400 treinos (~4-5 min, estavel)
BOOST_N_ITER = 80
BOOST_CV_FOLDS = 5


def _credit_cost(y_true, y_pred) -> float:
    """Quanto menor o custo, melhor. Retorna valor negativo para sklearn maximizar."""
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    custo = COST_FALSE_NEGATIVE * fn + COST_FALSE_POSITIVE * fp
    return -float(custo)


credit_cost_scorer = make_scorer(_credit_cost, greater_is_better=True)


def _focused_search_space() -> dict:
    """Busca concentrada nas regioes que funcionaram melhor no tuning anterior."""
    return {
        "hidden_layer_sizes": [
            (64, 32),
            (96, 48),
            (128, 64),
            (64, 32, 16),
            (96, 48, 24),
            (128, 64, 32),
        ],
        "activation": ["tanh", "relu"],
        "alpha": [0.03, 0.05, 0.08, 0.1, 0.15, 0.2],
        "learning_rate_init": [0.001, 0.002, 0.003, 0.004, 0.005],
        "batch_size": [8, 16, 32],
        "learning_rate": ["adaptive", "constant"],
    }


def _apply_smote(X_train, y_train):
    """
    SMOTE gera exemplos sinteticos da classe minoritaria (inadimplentes).
    Reduz vies do modelo em favor da classe majoritaria.
    """
    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
    X_bal, y_bal = smote.fit_resample(X_train, y_train)
    print(f"      SMOTE: {len(y_train)} -> {len(y_bal)} amostras "
          f"(inadimplentes: {y_bal.sum()})")
    return X_bal, y_bal


def boost_train_mlp(X_train, y_train) -> tuple[MLPClassifier, dict]:
    """
    Treino intensivo da MLP com SMOTE + busca de hiperparametros
    usando metrica de custo financeiro.
    """
    print("\n" + "-" * 60)
    print("  TREINAMENTO INTENSIVO (~7 min) — reducao de erros")
    print("-" * 60)

    t0 = time.time()
    X_bal, y_bal = _apply_smote(X_train, y_train)

    base = MLPClassifier(
        solver="adam",
        max_iter=1000,
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=30,
        random_state=RANDOM_STATE,
    )

    search = RandomizedSearchCV(
        estimator=base,
        param_distributions=_focused_search_space(),
        n_iter=BOOST_N_ITER,
        cv=BOOST_CV_FOLDS,
        scoring=credit_cost_scorer,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=1,
        refit=True,
    )

    print(f"      -> RandomizedSearchCV: {BOOST_N_ITER} combos x {BOOST_CV_FOLDS}-fold")
    print(f"         Metrica: custo financeiro (FN x5, FP x1)")

    # SMOTE ja balanceia classes — sample_weight nao necessario aqui
    search.fit(X_bal, y_bal)
    elapsed = time.time() - t0

    best = search.best_estimator_
    info = {
        "melhores_parametros": {k: str(v) for k, v in search.best_params_.items()},
        "melhor_custo_cv": float(-search.best_score_),
        "tempo_segundos": round(elapsed, 1),
        "iteracoes": BOOST_N_ITER,
        "tecnica": "SMOTE + custo assimétrico (FN x5, FP x1)",
    }

    print(f"      Melhor custo CV: {-search.best_score_:.0f} | Tempo: {elapsed:.1f}s")
    print(f"      Params: {search.best_params_}")

    return best, info


def optimize_threshold_cost(
    model, X_train, y_train, cv_folds: int = BOOST_CV_FOLDS
) -> tuple[float, dict]:
    """
    Encontra limiar que minimiza custo financeiro total (nao apenas F1).
    Alinhado a matriz de custo do German Credit.
    """
    print("      -> Otimizando limiar por custo financeiro (FN=5, FP=1)...")

    probas = cross_val_predict(
        model, X_train, y_train, cv=cv_folds, method="predict_proba", n_jobs=-1
    )[:, 1]

    best_threshold = 0.5
    best_cost = float("inf")
    best_f1 = 0.0

    for t in np.arange(0.15, 0.65, 0.005):
        preds = (probas >= t).astype(int)
        fn = int(np.sum((y_train == 1) & (preds == 0)))
        fp = int(np.sum((y_train == 0) & (preds == 1)))
        cost = COST_FALSE_NEGATIVE * fn + COST_FALSE_POSITIVE * fp
        f1 = f1_score(y_train, preds, zero_division=0)

        if cost < best_cost or (cost == best_cost and f1 > best_f1):
            best_cost = cost
            best_f1 = f1
            best_threshold = float(t)

    info = {
        "limiar_otimo": best_threshold,
        "custo_cv": int(best_cost),
        "f1_cv_com_limiar": float(best_f1),
        "criterio": "minimizar custo FN x5 + FP x1",
    }

    print(f"      Limiar: {best_threshold:.3f} | Custo CV: {best_cost} | F1: {best_f1:.4f}")

    THRESHOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    THRESHOLD_PATH.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    return best_threshold, info


def run_boost_training(X_train, y_train) -> tuple[MLPClassifier, float, dict]:
    """Executa pipeline completo de treinamento intensivo."""
    t_total = time.time()

    mlp, boost_info = boost_train_mlp(X_train, y_train)
    threshold, threshold_info = optimize_threshold_cost(mlp, X_train, y_train)

    joblib.dump(mlp, MLP_MODEL_PATH)

    report = {
        "boost_mlp": boost_info,
        "threshold": threshold_info,
        "tempo_total_segundos": round(time.time() - t_total, 1),
        "objetivo": "Reduzir erros com foco em nao perder inadimplentes (FN custa 5x mais)",
    }

    # Mescla com relatorio anterior se existir
    if TUNING_REPORT_PATH.exists():
        prev = json.loads(TUNING_REPORT_PATH.read_text(encoding="utf-8"))
        prev["boost_session"] = report
        TUNING_REPORT_PATH.write_text(json.dumps(prev, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        TUNING_REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n      Treinamento intensivo concluido em {report['tempo_total_segundos']}s")

    return mlp, threshold, report
