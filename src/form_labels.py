"""
Rotulos amigaveis para o formulario Streamlit.

Converte valores tecnicos do dataset (ex: '<0', '>=7') para texto claro em portugues.
O valor original e preservado internamente para a IA continuar funcionando.
"""

# Mapa completo: valor original do dataset -> rotulo exibido ao usuario
OPTION_LABELS: dict[str, dict[str, str]] = {
    "checking_status": {
        "<0": "Saldo negativo (menor que zero)",
        "0<=X<200": "Saldo entre zero e duzentos",
        ">=200": "Saldo maior ou igual a duzentos",
        "no checking": "Sem conta corrente",
    },
    "savings_status": {
        "<100": "Poupança menor que cem",
        "100<=X<500": "Poupança entre cem e quinhentos",
        "500<=X<1000": "Poupança entre quinhentos e mil",
        ">=1000": "Poupança maior ou igual a mil",
        "no known savings": "Sem poupança conhecida",
    },
    "employment": {
        "<1": "Menos de um ano de emprego",
        "1<=X<4": "Entre um e quatro anos de emprego",
        "4<=X<7": "Entre quatro e sete anos de emprego",
        ">=7": "Sete anos ou mais de emprego",
        "unemployed": "Desempregado",
    },
    "purpose": {
        "business": "Negócios / empresa",
        "domestic appliance": "Eletrodoméstico",
        "education": "Educação",
        "furniture/equipment": "Móveis ou equipamentos",
        "new car": "Carro novo",
        "other": "Outros",
        "radio/tv": "Rádio ou TV",
        "repairs": "Reparos",
        "retraining": "Recapacitação profissional",
        "used car": "Carro usado",
    },
    "credit_history": {
        "all paid": "Todos os créditos pagos",
        "critical/other existing credit": "Situação crítica ou outros créditos em aberto",
        "delayed previously": "Teve atrasos anteriores no pagamento",
        "existing paid": "Créditos atuais em dia",
        "no credits/all paid": "Sem histórico ou tudo pago em dia",
    },
    "personal_status": {
        "female div/dep/mar": "Feminino: divorciada, separada ou casada",
        "male div/sep": "Masculino: divorciado ou separado",
        "male mar/wid": "Masculino: casado ou viúvo",
        "male single": "Masculino: solteiro",
    },
    "other_parties": {
        "co applicant": "Co-solicitante (outra pessoa no pedido)",
        "guarantor": "Avalista / garantidor",
        "none": "Nenhum",
    },
    "property_magnitude": {
        "car": "Carro",
        "life insurance": "Seguro de vida",
        "no known property": "Sem patrimônio conhecido",
        "real estate": "Imóvel",
    },
    "other_payment_plans": {
        "bank": "Plano de pagamento no banco",
        "none": "Nenhum",
        "stores": "Crediário em lojas",
    },
    "housing": {
        "for free": "Moradia gratuita (cortesia)",
        "own": "Própria",
        "rent": "Alugada",
    },
    "job": {
        "high qualif/self emp/mgmt": "Alta qualificação, autônomo ou gestão",
        "skilled": "Profissional qualificado",
        "unemp/unskilled non res": "Desempregado ou não qualificado (não residente)",
        "unskilled resident": "Não qualificado (residente)",
    },
    "own_telephone": {
        "none": "Não possui",
        "yes": "Sim",
    },
    "foreign_worker": {
        "no": "Não",
        "yes": "Sim",
    },
}

# Dicas para o usuario leigo preencher cada campo dificil
FIELD_HELP: dict[str, str] = {
    "checking_status": (
        "Olhe o saldo médio da conta corrente do cliente. "
        "Saldo negativo aumenta o risco. 'Sem conta' significa que ele não possui conta corrente."
    ),
    "savings_status": (
        "Quanto o cliente tem guardado (poupança, reserva). "
        "Se não souber, escolha 'Sem poupança conhecida'."
    ),
    "employment": (
        "Há quanto tempo o cliente está no emprego atual de forma estável. "
        "Emprego recente ou desemprego aumentam o risco."
    ),
    "credit_history": (
        "O cliente já teve crédito antes? Pagou em dia ou atrasou? "
        "Atrasos anteriores indicam maior chance de inadimplência."
    ),
    "installment_commitment": (
        "Quanto das parcelas consome a renda (escala de 1 a 4). "
        "1 = pouco comprometimento, 4 = muito comprometido. "
        "Se não souber, use 2 ou 3 como estimativa."
    ),
    "personal_status": (
        "Estado civil e responsabilidades financeiras. "
        "Escolha a opção que mais se aproxima do perfil do cliente."
    ),
    "property_magnitude": (
        "Principal bem que o cliente possui: imóvel, carro, seguro de vida etc. "
        "Patrimônio maior pode reduzir o risco percebido."
    ),
    "other_parties": (
        "Alguém mais assina ou garante o crédito junto? "
        "Avalista ou co-solicitante pode reduzir o risco."
    ),
    "other_payment_plans": (
        "O cliente tem outras parcelas em banco ou lojas além desta compra?"
    ),
    "job": (
        "Nível da profissão: qualificado, autônomo/gestor, ou sem qualificação formal."
    ),
}

# Titulos das secoes com acentuacao correta
FORM_GROUP_TITLES = {
    "Situacao financeira e credito": "Situação financeira e crédito",
    "Perfil pessoal e profissional": "Perfil pessoal e profissional",
    "Historico e garantias": "Histórico e garantias",
}


def format_option_label(field: str, raw_value: str) -> str:
    """Retorna rotulo amigavel para exibir no selectbox."""
    raw = str(raw_value)
    if field in OPTION_LABELS and raw in OPTION_LABELS[field]:
        return OPTION_LABELS[field][raw]
    return _auto_format_label(raw)


def _auto_format_label(raw: str) -> str:
    """Fallback: substitui simbolos e capitaliza palavras."""
    text = raw
    replacements = [
        (">=", "Maior ou igual a "),
        ("<=", "Menor ou igual a "),
        ("<", "Menor que "),
        (">", "Maior que "),
    ]
    for sym, word in replacements:
        text = text.replace(sym, word)
    # Capitaliza cada palavra
    return " ".join(w.capitalize() for w in text.replace("/", " / ").split())


def build_display_maps(field: str, raw_options: list[str]) -> tuple[list[str], dict[str, str]]:
    """
    Cria lista de rotulos para o selectbox e mapa rotulo -> valor original.
    """
    display_to_raw: dict[str, str] = {}
    for raw in raw_options:
        label = format_option_label(field, raw)
        # Evita rotulos duplicados
        if label in display_to_raw:
            label = f"{label} ({raw})"
        display_to_raw[label] = raw
    display_labels = list(display_to_raw.keys())
    return display_labels, display_to_raw


def get_group_title(key: str) -> str:
    """Retorna titulo da secao com acentos corretos."""
    return FORM_GROUP_TITLES.get(key, key.replace("Situacao", "Situação").replace("credito", "crédito").replace("Historico", "Histórico"))
