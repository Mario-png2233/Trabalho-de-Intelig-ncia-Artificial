"""
Pré-processamento dos dados para treinamento da rede neural.

Converte variáveis categóricas em numéricas e normaliza features contínuas,
etapas essenciais antes de alimentar a MLP do Scikit-learn.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import PREPROCESSOR_PATH, RANDOM_STATE, TEST_SIZE


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """
    Cria pipeline de transformação conforme o tipo de cada coluna.

    - Numéricas: StandardScaler (média 0, desvio 1) — melhora convergência da MLP.
    - Categóricas: OneHotEncoder — transforma categorias em vetores binários.
    """
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_transformer = Pipeline(steps=[("scaler", StandardScaler())])
    categorical_transformer = Pipeline(
        steps=[("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )
    return preprocessor


def split_data(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Divide dados em treino e teste (80/20) com estratificação.

    A estratificação mantém a proporção de inadimplentes em ambos os conjuntos,
    importante quando a classe minoritária (inadimplência) é menos frequente.
    """
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def fit_and_save_preprocessor(
    X_train: pd.DataFrame, save_path: Path = PREPROCESSOR_PATH
) -> ColumnTransformer:
    """Ajusta o pré-processador no conjunto de treino e salva em disco."""
    preprocessor = build_preprocessor(X_train)
    preprocessor.fit(X_train)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, save_path)
    return preprocessor


def load_preprocessor(path: Path = PREPROCESSOR_PATH) -> ColumnTransformer:
    """Carrega pré-processador salvo (usado na inferência e no Streamlit)."""
    return joblib.load(path)


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Extrai nomes das features após OneHotEncoder + scaler."""
    try:
        return list(preprocessor.get_feature_names_out())
    except AttributeError:
        return [f"feature_{i}" for i in range(preprocessor.transform(pd.DataFrame()).shape[1])]


def save_feature_names(names: list[str], path: Path) -> None:
    """Persiste nomes das features transformadas para referência."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(names, ensure_ascii=False, indent=2), encoding="utf-8")
