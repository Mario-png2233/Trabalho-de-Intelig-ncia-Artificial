"""
Script principal de treinamento da IA de previsão de inadimplência.

Executa o pipeline completo:
1. Carrega dataset real
2. Pré-processa e divide treino/teste
3. Otimiza hiperparâmetros (RandomizedSearchCV — ~12-20 min)
4. Ajusta limiar de decisão
5. Avalia métricas e gera gráficos
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import FEATURE_NAMES_PATH, MODELS_DIR, OUTPUTS_DIR, THRESHOLD_PATH
from src.data_loader import load_credit_dataset, get_form_schema
from src.evaluate import run_full_evaluation
from src.models import train_and_save_all
from src.preprocessing import (
    fit_and_save_preprocessor,
    get_transformed_feature_names,
    save_feature_names,
    split_data,
)
from src.tuning import run_full_tuning


def _save_dataset_meta(X, feature_names: list[str]) -> None:
    """Persiste metadados das colunas para o frontend Streamlit."""
    meta_path = MODELS_DIR / "dataset_meta.json"
    schema = get_form_schema(X)
    meta_path.write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")


def main(use_tuning: bool = True) -> None:
    """Orquestra todo o fluxo de treinamento, otimização e avaliação."""
    print("=" * 60)
    print("  PREVISÃO DE INADIMPLÊNCIA — Treinamento da Rede Neural")
    print("=" * 60)

    # Etapa 1: Carregar dados reais
    print("\n[1/6] Carregando dataset real de análise de crédito...")
    X, y, feature_names = load_credit_dataset()
    print(f"      Amostras: {len(X)} | Variáveis: {len(feature_names)}")
    print(f"      Inadimplentes: {y.sum()} ({100 * y.mean():.1f}%)")

    # Etapa 2: Divisão treino/teste estratificada
    print("\n[2/6] Dividindo dados (80% treino / 20% teste)...")
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Etapa 3: Pré-processamento
    print("\n[3/6] Ajustando pré-processador (StandardScaler + OneHotEncoder)...")
    preprocessor = fit_and_save_preprocessor(X_train)
    X_train_t = preprocessor.transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    save_feature_names(get_transformed_feature_names(preprocessor), FEATURE_NAMES_PATH)
    _save_dataset_meta(X, feature_names)

    mlp_threshold = None
    tuning_report = None

    if use_tuning:
        # Etapa 4: Otimização avançada (~12-20 minutos)
        print("\n[4/6] Otimizando hiperparâmetros (RandomizedSearchCV)...")
        mlp, logistic, mlp_threshold, tuning_report = run_full_tuning(X_train_t, y_train)
        print(f"      MLP convergiu em {mlp.n_iter_} iterações.")
        print(f"      Perda final MLP: {mlp.loss_:.4f}")
        print(f"      Limiar de decisão MLP: {mlp_threshold:.2f}")
    else:
        print("\n[4/6] Treinamento rapido (sem tuning)...")
        mlp, logistic = train_and_save_all(X_train_t, y_train)
        print(f"      MLP convergiu em {mlp.n_iter_} iteracoes.")
        # Limiar padrao 0.5 — evita usar limiar antigo de treino otimizado
        THRESHOLD_PATH.write_text(
            json.dumps({"limiar_otimo": 0.5, "modo": "rapido"}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # Etapa 5: Avaliação
    print("\n[5/6] Avaliando modelos no conjunto de teste...")
    report = run_full_evaluation(
        mlp, logistic, X_test_t, y_test,
        mlp_threshold=mlp_threshold,
        tuning_report=tuning_report,
    )

    # Etapa 6: Resumo
    print("\n[6/6] Resumo final")
    print("\n" + "=" * 60)
    print("  RESULTADOS NO CONJUNTO DE TESTE")
    print("=" * 60)
    for modelo in report["modelos"]:
        m = modelo["metricas"]
        th = modelo.get("threshold")
        extra = f" (limiar={th:.2f})" if th else ""
        print(f"\n  {modelo['nome']}{extra}:")
        print(f"    Acurácia:  {m['acuracia']:.4f}")
        print(f"    Precisão:  {m['precisao']:.4f}")
        print(f"    Recall:    {m['recall']:.4f}")
        print(f"    F1-Score:  {m['f1_score']:.4f}")

    print(f"\n  Melhor F1-Score: {report['melhor_f1']}")
    print(f"  Hipótese H2: {report['hipotese_h2']}")

    if tuning_report:
        print(f"\n  Tempo total de otimização: {tuning_report['tempo_total_otimizacao_segundos']}s")

    print(f"\n  Modelos salvos em: {MODELS_DIR}")
    print(f"  Gráficos salvos em: {OUTPUTS_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Treinar IA de previsão de inadimplência")
    parser.add_argument(
        "--rapido",
        action="store_true",
        help="Pula o tuning avançado (~20s em vez de ~12-20 min)",
    )
    args = parser.parse_args()
    main(use_tuning=not args.rapido)
