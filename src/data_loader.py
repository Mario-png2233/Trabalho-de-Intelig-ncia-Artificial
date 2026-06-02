"""
Carregamento do dataset real de análise de crédito.

Utilizamos o conjunto 'credit-g' (German Credit Data) — base clássica de
análise de crédito e inadimplência, com 1.000 registros reais.

O arquivo local `data/credit-g.arff` evita dependência de internet após o download.
"""
from pathlib import Path

import pandas as pd
from scipy.io import arff

from src.config import BASE_DIR, OPENML_DATASET

DATA_PATH = BASE_DIR / "data" / "credit-g.arff"


# Descrições amigáveis para pequenas empresas (mapeamento das colunas originais)
FEATURE_DESCRIPTIONS = {
    "checking_status": "Situação da conta corrente do cliente",
    "duration": "Prazo do crédito (meses)",
    "credit_history": "Histórico de crédito anterior",
    "purpose": "Finalidade do crédito",
    "credit_amount": "Valor solicitado do crédito",
    "savings_status": "Nível de poupança / reserva financeira",
    "employment": "Tempo de emprego estável",
    "installment_commitment": "Comprometimento de parcelas (% da renda)",
    "personal_status": "Estado civil / responsabilidades",
    "other_parties": "Outros garantidores ou coobrigados",
    "residence_since": "Tempo de residência no endereço atual (anos)",
    "property_magnitude": "Patrimônio (imóvel, carro etc.)",
    "age": "Idade do cliente",
    "other_payment_plans": "Outros planos de pagamento em andamento",
    "housing": "Tipo de moradia (própria, alugada etc.)",
    "existing_credits": "Quantidade de créditos existentes",
    "job": "Qualificação profissional",
    "num_dependents": "Número de dependentes",
    "own_telephone": "Possui telefone fixo",
    "foreign_worker": "Trabalhador estrangeiro",
}

# Campos categoricos — exibidos como menu de selecao no formulario
CATEGORICAL_FIELDS = {
    "checking_status",
    "credit_history",
    "purpose",
    "savings_status",
    "employment",
    "personal_status",
    "other_parties",
    "property_magnitude",
    "other_payment_plans",
    "housing",
    "job",
    "own_telephone",
    "foreign_worker",
}

# Campos numericos inteiros — idade, prazo, quantidades etc.
INTEGER_FIELDS = {
    "duration",
    "age",
    "residence_since",
    "existing_credits",
    "num_dependents",
    "installment_commitment",
}

# Agrupamento visual do formulario (Streamlit) — chaves internas sem acento
FORM_GROUPS = {
    "Situacao financeira e credito": [
        "checking_status",
        "credit_amount",
        "duration",
        "purpose",
        "savings_status",
        "installment_commitment",
    ],
    "Perfil pessoal e profissional": [
        "age",
        "personal_status",
        "employment",
        "residence_since",
        "housing",
        "job",
        "num_dependents",
        "own_telephone",
        "foreign_worker",
    ],
    "Historico e garantias": [
        "credit_history",
        "other_parties",
        "property_magnitude",
        "other_payment_plans",
        "existing_credits",
    ],
}


def get_value_options(X: pd.DataFrame) -> dict[str, list[str]]:
    """Lista opcoes validas por campo categorico (para selectbox no front)."""
    options = {}
    for col in CATEGORICAL_FIELDS:
        if col in X.columns:
            options[col] = sorted(X[col].astype(str).unique().tolist())
    return options


def get_form_schema(X: pd.DataFrame) -> dict:
    """Metadados completos do formulario para interface e treinamento."""
    sample = X.iloc[0].astype(str).to_dict()
    return {
        "feature_names": list(X.columns),
        "sample_row": sample,
        "value_options": get_value_options(X),
        "integer_fields": sorted(INTEGER_FIELDS),
        "categorical_fields": sorted(CATEGORICAL_FIELDS),
        "form_groups": FORM_GROUPS,
    }


def _decode_arff_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Converte bytes do ARFF para strings legíveis."""
    decoded = raw_df.copy()
    for col in decoded.columns:
        if decoded[col].dtype == object:
            decoded[col] = decoded[col].apply(
                lambda v: v.decode("utf-8") if isinstance(v, bytes) else v
            )
    return decoded


def _load_from_local_arff() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Carrega dataset a partir do arquivo ARFF incluído no projeto."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {DATA_PATH}. "
            "Baixe de https://github.com/Waikato/weka-3.8/blob/master/wekadocs/data/credit-g.arff"
        )

    data, _meta = arff.loadarff(str(DATA_PATH))
    df = _decode_arff_dataframe(pd.DataFrame(data))

    y = df["class"].map({"bad": 1, "good": 0}).astype(int)
    y.name = "inadimplente"
    X = df.drop(columns=["class"])
    return X, y, list(X.columns)


def _load_from_openml() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Fallback: baixa dataset do OpenML (requer internet)."""
    from sklearn.datasets import fetch_openml

    dataset = fetch_openml(OPENML_DATASET, version=1, as_frame=True, parser="auto")
    X = dataset.data.copy()
    y = dataset.target.map({"bad": 1, "good": 0}).astype(int)
    y.name = "inadimplente"
    return X, y, list(X.columns)


def load_credit_dataset() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """
    Retorna o dataset de crédito (variáveis X e rótulo y).

    Prioridade: arquivo local → OpenML (online).
    """
    if DATA_PATH.exists():
        return _load_from_local_arff()
    return _load_from_openml()


def get_feature_descriptions() -> dict[str, str]:
    """Retorna descrições das variáveis para documentação e interface."""
    return FEATURE_DESCRIPTIONS.copy()
