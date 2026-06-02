"""
Avaliação de desempenho dos modelos com métricas exigidas pelo projeto.

Calcula acurácia, precisão, recall e F1-Score a partir da matriz de confusão.
Gera gráficos (matriz de confusão e comparação de métricas) para o relatório.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import METRICS_PATH, OUTPUTS_DIR


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    """
    Calcula métricas principais para classificação binária de inadimplência.

    Classe positiva (1) = cliente inadimplente — foco do recall e F1.
    """
    return {
        "acuracia": float(accuracy_score(y_true, y_pred)),
        "precisao": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def evaluate_model(
    model, X_test, y_test, model_name: str, threshold: float | None = None
) -> dict:
    """
    Avalia um modelo treinado e retorna métricas + relatório textual.

    Se threshold for informado, usa limiar customizado nas probabilidades
    (melhora recall de inadimplentes após otimização).
    """
    if threshold is not None:
        from src.tuning import predict_with_threshold

        y_pred = predict_with_threshold(model, X_test, threshold)
    else:
        y_pred = model.predict(X_test)

    metrics = compute_metrics(y_test, y_pred)
    report = classification_report(
        y_test,
        y_pred,
        target_names=["Adimplente (0)", "Inadimplente (1)"],
        zero_division=0,
    )
    return {
        "modelo": model_name,
        "metricas": metrics,
        "relatorio": report,
        "y_pred": y_pred,
        "threshold": threshold,
    }


def plot_confusion_matrix(
    y_true, y_pred, title: str, save_path: Path
) -> None:
    """Gera heatmap da matriz de confusão (VP, VN, FP, FN)."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Adimplente", "Inadimplente"],
        yticklabels=["Adimplente", "Inadimplente"],
    )
    plt.xlabel("Predição")
    plt.ylabel("Valor Real")
    plt.title(title)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_metrics_comparison(results: list[dict], save_path: Path) -> None:
    """Compara barras de acurácia, precisão, recall e F1 entre modelos."""
    labels = ["Acurácia", "Precisão", "Recall", "F1-Score"]
    keys = ["acuracia", "precisao", "recall", "f1_score"]

    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(10, 6))
    for i, result in enumerate(results):
        values = [result["metricas"][k] for k in keys]
        offset = (i - 0.5) * width
        bars = plt.bar(x + offset, values, width, label=result["modelo"])
        for bar, val in zip(bars, values):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.xticks(x, labels)
    plt.ylim(0, 1.15)
    plt.ylabel("Score")
    plt.title("Comparação de Métricas — MLP vs Regressão Logística")
    plt.legend()
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def save_metrics_report(
    results: list[dict], path: Path = METRICS_PATH, tuning_report: dict | None = None
) -> dict:
    """
    Salva métricas em JSON e retorna estrutura consolidada para o README/Streamlit.
    """
    payload = {
        "modelos": [
            {
                "nome": r["modelo"],
                "metricas": r["metricas"],
                "relatorio": r["relatorio"],
                "threshold": r.get("threshold"),
            }
            for r in results
        ]
    }

    if tuning_report:
        payload["otimizacao"] = tuning_report

    # Indica qual modelo teve melhor F1 (validação da hipótese H2)
    best = max(results, key=lambda r: r["metricas"]["f1_score"])
    payload["melhor_f1"] = best["modelo"]
    payload["hipotese_h2"] = (
        "MLP superior ao baseline"
        if "MLP" in best["modelo"]
        else "Baseline superior ou equivalente à MLP"
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def run_full_evaluation(
    mlp_model, logistic_model, X_test, y_test, mlp_threshold: float | None = None,
    tuning_report: dict | None = None,
) -> dict:
    """
    Avalia ambos os modelos, gera gráficos e salva relatório completo.
    """
    mlp_label = "Rede Neural (MLP) — Otimizada" if mlp_threshold else "Rede Neural (MLP)"
    mlp_result = evaluate_model(
        mlp_model, X_test, y_test, mlp_label, threshold=mlp_threshold
    )
    logistic_result = evaluate_model(
        logistic_model, X_test, y_test, "Regressão Logística (Baseline)"
    )
    results = [mlp_result, logistic_result]

    plot_confusion_matrix(
        y_test,
        mlp_result["y_pred"],
        f"Matriz de Confusão — {mlp_label}",
        OUTPUTS_DIR / "confusion_matrix_mlp.png",
    )
    plot_confusion_matrix(
        y_test,
        logistic_result["y_pred"],
        "Matriz de Confusão — Regressão Logística",
        OUTPUTS_DIR / "confusion_matrix_logistic.png",
    )
    plot_metrics_comparison(results, OUTPUTS_DIR / "comparacao_metricas.png")

    return save_metrics_report(results, tuning_report=tuning_report)
