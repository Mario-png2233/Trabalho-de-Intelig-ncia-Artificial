"""
Treinamento intensivo (~7 min) focado em reduzir erros de classificacao.

Usa SMOTE, custo assimétrico e limiar otimizado por custo financeiro.
Execute: python train_boost.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.boost_training import run_boost_training
from src.config import FEATURE_NAMES_PATH, LOGISTIC_MODEL_PATH, MODELS_DIR, OUTPUTS_DIR
from src.data_loader import load_credit_dataset
from src.evaluate import run_full_evaluation
from src.models import save_model, train_logistic
from src.preprocessing import (
    fit_and_save_preprocessor,
    get_transformed_feature_names,
    save_feature_names,
    split_data,
)


def main() -> None:
    print("=" * 60)
    print("  TREINAMENTO INTENSIVO — Reducao de Erros")
    print("=" * 60)

    X, y, feature_names = load_credit_dataset()
    X_train, X_test, y_train, y_test = split_data(X, y)

    print("\n[1/4] Pre-processamento...")
    preprocessor = fit_and_save_preprocessor(X_train)
    X_train_t = preprocessor.transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    save_feature_names(get_transformed_feature_names(preprocessor), FEATURE_NAMES_PATH)

    print("\n[2/4] Treinamento intensivo MLP (~7 min)...")
    mlp, threshold, boost_report = run_boost_training(X_train_t, y_train)

    print("\n[3/4] Retreinando baseline para comparacao...")
    logistic = train_logistic(X_train_t, y_train)
    save_model(logistic, LOGISTIC_MODEL_PATH)

    print("\n[4/4] Avaliacao no conjunto de teste...")
    report = run_full_evaluation(
        mlp, logistic, X_test_t, y_test,
        mlp_threshold=threshold,
        tuning_report=boost_report,
    )

    print("\n" + "=" * 60)
    print("  RESULTADOS APOS TREINAMENTO INTENSIVO")
    print("=" * 60)
    for modelo in report["modelos"]:
        m = modelo["metricas"]
        th = modelo.get("threshold")
        extra = f" (limiar={th:.3f})" if th else ""
        print(f"\n  {modelo['nome']}{extra}:")
        print(f"    Acuracia:  {m['acuracia']:.4f}")
        print(f"    Precisao:  {m['precisao']:.4f}")
        print(f"    Recall:    {m['recall']:.4f}")
        print(f"    F1-Score:  {m['f1_score']:.4f}")

    print(f"\n  Melhor F1: {report['melhor_f1']}")
    print(f"  Tempo boost: {boost_report['tempo_total_segundos']}s")
    print(f"  Modelos: {MODELS_DIR}")
    print(f"  Graficos: {OUTPUTS_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
