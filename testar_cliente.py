"""
Teste manual da IA — analisa um cliente pelo terminal.

Uso:
  python testar_cliente.py              # usa exemplo do dataset
  python testar_cliente.py --interativo # preenche campos manualmente
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import (
    LOGISTIC_MODEL_PATH,
    MLP_MODEL_PATH,
    PREPROCESSOR_PATH,
    THRESHOLD_PATH,
)
from src.data_loader import get_feature_descriptions, load_credit_dataset
from src.tuning import predict_with_threshold


def carregar_modelos():
    """Carrega MLP, baseline e pre-processador do disco."""
    if not MLP_MODEL_PATH.exists():
        print("ERRO: Modelos nao encontrados. Execute primeiro:")
        print("  python train_boost.py")
        print("  ou: python train.py --rapido")
        sys.exit(1)

    mlp = joblib.load(MLP_MODEL_PATH)
    logistic = joblib.load(LOGISTIC_MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    threshold = 0.5
    if THRESHOLD_PATH.exists():
        threshold = float(
            json.loads(THRESHOLD_PATH.read_text(encoding="utf-8")).get("limiar_otimo", 0.5)
        )

    return mlp, logistic, preprocessor, threshold


def analisar_cliente(dados: dict, mlp, logistic, preprocessor, threshold: float) -> None:
    """Exibe resultado da analise de credito para um cliente."""
    df = pd.DataFrame([dados])
    X = preprocessor.transform(df)

    prob_mlp = mlp.predict_proba(X)[0][1]
    pred_mlp = int(prob_mlp >= threshold)
    prob_log = logistic.predict_proba(X)[0][1]
    pred_log = int(logistic.predict(X)[0])

    print("\n" + "=" * 55)
    print("  RESULTADO DA ANALISE DE CREDITO")
    print("=" * 55)

    for nome, desc in get_feature_descriptions().items():
        if nome in dados:
            print(f"  {desc}: {dados[nome]}")

    print("-" * 55)
    print(f"  REDE NEURAL (MLP)  | Prob: {prob_mlp:.1%} | Limiar: {threshold:.2f}")
    print(f"    -> {'INADIMPLENTE (alto risco)' if pred_mlp == 1 else 'ADIMPLENTE (baixo risco)'}")

    print(f"  REGRESSAO LOGISTICA | Prob: {prob_log:.1%}")
    print(f"    -> {'INADIMPLENTE (alto risco)' if pred_log == 1 else 'ADIMPLENTE (baixo risco)'}")

    print("-" * 55)
    if pred_mlp == 1:
        print("  Recomendacao: exigir garantia, reduzir limite ou pagamento a vista.")
    else:
        print("  Recomendacao: perfil favoravel para credito a prazo.")
    print("=" * 55 + "\n")


def modo_interativo(meta: dict) -> dict:
    """Pergunta cada campo no terminal."""
    print("\nPreencha os dados do cliente (Enter = valor padrao):\n")
    dados = {}
    sample = meta["sample_row"]
    options = meta.get("value_options", {})

    for campo, valor_padrao in sample.items():
        desc = get_feature_descriptions().get(campo, campo)
        if campo in options:
            print(f"  {desc}")
            for i, opt in enumerate(options[campo]):
                print(f"    [{i}] {opt}")
            idx = input(f"  Escolha (0-{len(options[campo])-1}) [padrao={options[campo].index(str(valor_padrao)) if str(valor_padrao) in options[campo] else 0}]: ").strip()
            dados[campo] = options[campo][int(idx)] if idx.isdigit() else str(valor_padrao)
        else:
            val = input(f"  {desc} [{valor_padrao}]: ").strip()
            dados[campo] = val if val else str(valor_padrao)

    return dados


def main() -> None:
    parser = argparse.ArgumentParser(description="Testar IA manualmente")
    parser.add_argument("--interativo", action="store_true", help="Preencher dados manualmente")
    args = parser.parse_args()

    mlp, logistic, preprocessor, threshold = carregar_modelos()
    meta_path = Path("models/dataset_meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    if args.interativo:
        dados = modo_interativo(meta)
    else:
        # Exemplo 1 do dataset + um inadimplente real (se existir)
        X, y, _ = load_credit_dataset()
        idx = int(y[y == 1].index[0])  # primeiro inadimplente
        dados = X.loc[idx].astype(str).to_dict()
        print(f"\nUsando cliente REAL inadimplente do dataset (indice {idx}).")
        print("Use --interativo para digitar seus proprios dados.\n")

    analisar_cliente(dados, mlp, logistic, preprocessor, threshold)


if __name__ == "__main__":
    main()
