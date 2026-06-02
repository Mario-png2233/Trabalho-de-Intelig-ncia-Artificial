"""
Interface web (Streamlit) para demonstração da solução.

Permite:
- Visualizar métricas do treinamento
- Simular análise de crédito de um cliente
- Comparar predição da MLP com o baseline
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Adiciona raiz do projeto ao path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import (
    LOGISTIC_MODEL_PATH,
    METRICS_PATH,
    MLP_MODEL_PATH,
    OUTPUTS_DIR,
    PREPROCESSOR_PATH,
    THRESHOLD_PATH,
)
from src.data_loader import get_feature_descriptions, get_form_schema
from src.form_labels import FIELD_HELP, build_display_maps, get_group_title

st.set_page_config(
    page_title="Previsão de Inadimplência",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Previsão de Inadimplência em Pequenas Empresas")
st.markdown(
    """
    Sistema de **Inteligência Artificial** baseado em **Rede Neural Artificial (MLP)**
    para classificar clientes com potencial de inadimplência, conforme projeto acadêmico UNIUBE.
    """
)


@st.cache_data
def load_metrics():
    """Carrega métricas salvas após o treinamento."""
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return None


@st.cache_resource
def load_threshold():
    """Carrega limiar de decisao otimizado da MLP (0.5 se treino rapido)."""
    if THRESHOLD_PATH.exists():
        data = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
        return float(data.get("limiar_otimo", 0.5))
    return 0.5


@st.cache_resource
def load_artifacts():
    """Carrega modelos e pre-processador do disco."""
    if not MLP_MODEL_PATH.exists():
        return None, None, None, None

    try:
        mlp = joblib.load(MLP_MODEL_PATH)
        logistic = joblib.load(LOGISTIC_MODEL_PATH)
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        meta_path = ROOT / "models" / "dataset_meta.json"
        if not meta_path.exists():
            return None, None, None, None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return mlp, logistic, preprocessor, meta
    except Exception as exc:
        st.error(f"Erro ao carregar modelos: {exc}")
        return None, None, None, None


def _render_form_field(col, field: str, desc: str, sample: dict, meta: dict) -> str | int | float:
    """Renderiza selectbox com rotulos amigaveis ou numero inteiro."""
    options = meta.get("value_options", {})
    integer_fields = set(meta.get("integer_fields", []))
    val = sample.get(field, "")
    help_text = FIELD_HELP.get(field)

    if field in options and options[field]:
        raw_opts = options[field]
        display_labels, display_to_raw = build_display_maps(field, raw_opts)
        raw_default = str(val)
        default_label = next(
            (lbl for lbl, raw in display_to_raw.items() if raw == raw_default),
            display_labels[0],
        )
        default_idx = display_labels.index(default_label)
        chosen = col.selectbox(
            desc,
            display_labels,
            index=default_idx,
            key=field,
            help=help_text,
        )
        return display_to_raw[chosen]

    try:
        num_val = float(val)
        if field in integer_fields:
            return col.number_input(
                desc,
                min_value=0,
                max_value=1000,
                value=int(num_val),
                step=1,
                format="%d",
                key=field,
                help=help_text,
            )
        return col.number_input(
            desc,
            min_value=0.0,
            value=num_val,
            step=1.0,
            format="%.0f",
            key=field,
            help=help_text,
        )
    except (ValueError, TypeError):
        return col.text_input(desc, value=str(val), key=field, help=help_text)


def _load_form_meta(meta: dict) -> dict:
    """Garante opcoes do formulario mesmo se dataset_meta.json estiver desatualizado."""
    if meta.get("value_options"):
        return meta
    from src.data_loader import load_credit_dataset

    X, _, _ = load_credit_dataset()
    return get_form_schema(X)


def render_training_status():
    """Exibe aviso se o treinamento ainda nao foi executado."""
    metrics = load_metrics()
    if metrics is None:
        st.warning(
            "Modelos ainda nao treinados. Execute setup.bat ou python train.py "
            "e recarregue esta pagina."
        )
        st.code("python train.py", language="bash")
        return False
    return True


tab_predicao, tab_metricas, tab_sobre = st.tabs(
    ["🔮 Análise de Cliente", "📈 Métricas", "ℹ️ Sobre o Projeto"]
)

# --- Aba: Métricas ---
with tab_metricas:
    st.header("Desempenho dos Modelos")
    if render_training_status():
        metrics = load_metrics()
        cols = st.columns(2)
        for i, modelo in enumerate(metrics["modelos"]):
            with cols[i]:
                st.subheader(modelo["nome"])
                m = modelo["metricas"]
                st.metric("Acurácia", f"{m['acuracia']:.2%}")
                st.metric("Precisão", f"{m['precisao']:.2%}")
                st.metric("Recall", f"{m['recall']:.2%}")
                st.metric("F1-Score", f"{m['f1_score']:.2%}")
                with st.expander("Relatório completo"):
                    st.text(modelo["relatorio"])

        st.info(f"**Melhor F1-Score:** {metrics['melhor_f1']} — {metrics['hipotese_h2']}")

        if "otimizacao" in metrics:
            with st.expander("Detalhes da otimização avançada"):
                opt = metrics["otimizacao"]
                st.json(opt)
                st.caption(
                    f"Tempo de otimização: {opt.get('tempo_total_otimizacao_segundos', '?')}s"
                )

        chart_path = OUTPUTS_DIR / "comparacao_metricas.png"
        if chart_path.exists():
            st.image(str(chart_path), caption="Comparação visual das métricas")

        col_cm1, col_cm2 = st.columns(2)
        mlp_cm = OUTPUTS_DIR / "confusion_matrix_mlp.png"
        log_cm = OUTPUTS_DIR / "confusion_matrix_logistic.png"
        if mlp_cm.exists():
            col_cm1.image(str(mlp_cm), caption="Matriz de Confusão — MLP")
        if log_cm.exists():
            col_cm2.image(str(log_cm), caption="Matriz de Confusão — Baseline")

# --- Aba: Predição ---
with tab_predicao:
    st.header("Simular Análise de Crédito")
    st.markdown(
        "Preencha os dados do cliente. A IA estimará o risco de inadimplência "
        "com base no histórico financeiro e perfil."
    )

    mlp, logistic, preprocessor, meta = load_artifacts()

    if mlp is None:
        render_training_status()
    else:
        descriptions = get_feature_descriptions()
        sample = meta["sample_row"]
        form_meta = _load_form_meta(meta)
        form_groups = form_meta.get("form_groups", {"Dados do cliente": list(sample.keys())})

        with st.expander("Como preencher os campos mais difíceis?", expanded=False):
            st.markdown(
                """
                **Conta corrente:** olhe se o saldo costuma ser negativo, baixo ou confortável.  
                **Poupança:** quanto o cliente tem guardado — se não souber, use *Sem poupança conhecida*.  
                **Emprego:** tempo no trabalho atual — emprego estável reduz risco.  
                **Histórico de crédito:** se já atrasou pagamentos antes, escolha *Teve atrasos anteriores*.  
                **Comprometimento (1–4):** quanto a renda já vai em parcelas — 1 = pouco, 4 = muito.  
                **Patrimônio:** imóvel ou carro próprio indica mais segurança financeira.  
                **Avalista:** se alguém garante a compra, escolha *Avalista / garantidor*.

                Passe o mouse sobre o **?** ao lado de cada campo para ver uma dica rápida.
                """
            )

        with st.form("form_cliente"):
            st.caption("Selecione as opções nos menus. Campos numéricos aceitam apenas valores inteiros.")
            input_data = {}

            for idx, (group_key, fields) in enumerate(form_groups.items()):
                group_title = get_group_title(group_key)
                with st.expander(group_title, expanded=(idx == 0)):
                    col_a, col_b = st.columns(2)
                    mid = (len(fields) + 1) // 2

                    for i, field in enumerate(fields):
                        col = col_a if i < mid else col_b
                        desc = descriptions.get(field, field)
                        input_data[field] = _render_form_field(
                            col, field, desc, sample, form_meta
                        )

            submitted = st.form_submit_button("Analisar Risco", type="primary")

        if submitted:
            df_input = pd.DataFrame([input_data])
            X_transformed = preprocessor.transform(df_input)
            threshold = load_threshold()

            prob_mlp = mlp.predict_proba(X_transformed)[0][1]
            pred_mlp = 1 if prob_mlp >= threshold else 0
            pred_log = logistic.predict(X_transformed)[0]
            prob_log = logistic.predict_proba(X_transformed)[0][1]

            st.divider()
            st.subheader("Resultado da Análise")

            risco_mlp = (
                "🔴 ALTO RISCO — Provável inadimplência"
                if pred_mlp == 1
                else "🟢 BAIXO RISCO — Provável adimplência"
            )
            risco_log = "🔴 ALTO RISCO" if pred_log == 1 else "🟢 BAIXO RISCO"

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("### Rede Neural (MLP) — Otimizada")
                st.markdown(f"**{risco_mlp}**")
                st.progress(
                    min(prob_mlp, 1.0),
                    text=f"Probabilidade: {prob_mlp:.1%} | Limiar: {threshold:.2f}",
                )
            with c2:
                st.markdown("### Regressão Logística (Baseline)")
                st.markdown(f"**{risco_log}**")
                st.progress(
                    min(prob_log, 1.0),
                    text=f"Probabilidade de inadimplência: {prob_log:.1%}",
                )

            if pred_mlp == 1:
                st.warning(
                    "Recomendação: avaliar garantias, reduzir limite de crédito "
                    "ou exigir pagamento à vista."
                )
            else:
                st.success(
                    "Recomendação: cliente com perfil favorável para concessão de crédito a prazo."
                )

# --- Aba: Sobre ---
with tab_sobre:
    st.header("Sobre o Projeto")
    st.markdown(
        """
        ### Problema
        Pequenas empresas frequentemente concedem crédito com base em critérios subjetivos,
        aumentando o risco de inadimplência e comprometendo o fluxo de caixa.

        ### Solução
        Rede Neural **MLP (Multilayer Perceptron)** treinada com variáveis de fácil obtenção
        (histórico financeiro, renda, tempo de emprego, valor do crédito etc.) para classificar
        clientes com potencial de inadimplência.

        ### Dataset
        Base real **German Credit (UCI/OpenML)** — 1.000 registros de concessão de crédito,
        referência acadêmica em análise de risco.

        ### Tecnologias
        - Python, Pandas, NumPy
        - Scikit-learn (MLP + Regressão Logística)
        - Matplotlib, Seaborn
        - Streamlit (interface de demonstração)
        """
    )

    with st.expander("Variáveis utilizadas"):
        desc = get_feature_descriptions()
        for nome, texto in desc.items():
            st.markdown(f"- **{nome}**: {texto}")
