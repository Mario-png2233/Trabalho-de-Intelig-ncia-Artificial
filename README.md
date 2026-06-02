# Previsão de Inadimplência em Pequenas Empresas

Projeto acadêmico de **Inteligência Artificial** (UNIUBE — 2026/1) que desenvolve e avalia uma **Rede Neural Artificial (MLP)** para classificar clientes com potencial de inadimplência, comparando os resultados com um **baseline de Regressão Logística**.

---

## Resumo do que foi implementado

| Componente | Descrição |
|------------|-----------|
| **Problema** | Previsão de inadimplência em clientes de pequenas empresas |
| **IA principal** | MLP (Multilayer Perceptron) — Scikit-learn |
| **Baseline** | Regressão Logística para comparação (H2) |
| **Dataset** | German Credit (UCI) — 1.000 registros reais em `data/credit-g.arff` |
| **Métricas (último treino otimizado)** | MLP: recall **80%**, F1 **0,60** · Baseline: recall 77%, F1 **0,61** |
| **Otimização** | 400 combinações + refinamento GridSearch (~12 min / 2405 treinos) |
| **Gráficos** | Matriz de confusão + comparação de métricas em `outputs/` |
| **Interface** | Streamlit — simulação de análise de crédito e visualização de resultados |
| **Artefatos** | Modelos serializados (`.pkl`), gráficos PNG e relatório JSON |

---

## Tecnologias utilizadas

Conforme seção **2.5** do artigo e requisitos do projeto:

- **Python 3.10+**
- **Pandas** e **NumPy** — manipulação de dados
- **Scikit-learn** — MLP, Regressão Logística, métricas e pré-processamento
- **Matplotlib** e **Seaborn** — gráficos e visualizações
- **Streamlit** — frontend de demonstração (pitch e UX)
- **Joblib** — persistência dos modelos treinados
- **GitHub** — controle de versão (repositório do código-fonte)

---

## Estrutura do projeto

```
Trabalho_IA/
├── train.py              # Script principal de treinamento
├── main.py               # Atalho para train.py
├── requirements.txt      # Dependências Python
├── README.md             # Este arquivo
├── src/
│   ├── config.py         # Configurações e hiperparâmetros
│   ├── data_loader.py    # Carregamento do dataset real
│   ├── preprocessing.py  # Normalização e encoding
│   ├── models.py         # MLP e Regressão Logística
│   └── evaluate.py       # Métricas e gráficos
├── app/
│   └── streamlit_app.py  # Interface web de demonstração
├── models/               # Modelos treinados (.pkl)
└── outputs/              # Gráficos e metricas.json
```

---

## Passo a passo: como treinar a IA

### Pré-requisitos

- Python 3.10 ou superior instalado
- Conexão com internet (apenas na **primeira execução**, para baixar o dataset do OpenML)

### 1. Clonar ou abrir o projeto

```bash
cd C:\Users\User\OneDrive\Desktop\Trabalho_IA
```

### 2. Criar ambiente virtual (recomendado)

**Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Instalar dependências

```bash
pip install -r requirements.txt
```

### 4. Executar o treinamento

```bash
python train.py
```

**Tempo médio de espera:**

| Etapa | Tempo estimado |
|-------|----------------|
| Instalação das dependências (`pip install`) | 2 a 5 minutos (só na 1ª vez) |
| Treinamento otimizado (`python train.py`) | **10 a 15 minutos** (400 combinações + refinamento) |
| Treinamento rápido (`python train.py --rapido`) | 20 a 40 segundos |
| Interface Streamlit (opcional) | 5 a 10 segundos para abrir |

> O dataset já está incluído em `data/credit-g.arff`, então **não é necessário internet** para treinar.

O script executa automaticamente as **5 etapas** abaixo:

| Etapa | O que acontece |
|-------|----------------|
| **1. Carregar dados** | Lê o dataset *German Credit* local — 1.000 clientes, 20 variáveis |
| **2. Dividir dados** | 80% treino / 20% teste, com estratificação (mantém proporção de inadimplentes) |
| **3. Pré-processar** | Variáveis numéricas normalizadas (StandardScaler); categóricas convertidas (OneHotEncoder) |
| **4. Treinar modelos** | **RandomizedSearchCV** (400 combinações, 5-fold CV) + **GridSearch** de refinamento + limiar de decisão |
| **5. Avaliar** | Calcula acurácia, precisão, recall, F1; gera gráficos e salva `outputs/metricas.json` |

### 5. Verificar os resultados

Após o treinamento, confira:

- **Terminal** — métricas impressas na tela
- **`outputs/metricas.json`** — relatório completo em JSON
- **`outputs/comparacao_metricas.png`** — gráfico comparativo MLP vs baseline
- **`outputs/confusion_matrix_*.png`** — matrizes de confusão
- **`models/`** — arquivos `.pkl` dos modelos prontos para uso

### 6. Abrir a interface de demonstração (opcional, recomendado para o pitch)

```bash
streamlit run app/streamlit_app.py
```

O navegador abrirá uma página com:

- **Análise de Cliente** — simule concessão de crédito e veja a predição da IA
- **Métricas** — visualização dos resultados do treinamento
- **Sobre o Projeto** — contexto e variáveis utilizadas

---

## Como funciona o treinamento (visão técnica)

```
Dados brutos → Pré-processamento → Treino MLP (backpropagation)
                                 → Treino Regressão Logística
                                              ↓
                                    Avaliação no conjunto de teste
                                              ↓
                              Métricas + Gráficos + Modelos salvos
```

1. **Entrada**: variáveis como valor do crédito, idade, histórico financeiro, tempo de emprego etc.
2. **Saída**: classificação binária — `0` adimplente / `1` inadimplente
3. **Backpropagation**: o Scikit-learn ajusta os pesos da MLP iterativamente para minimizar o erro
4. **Comparação**: F1-Score da MLP vs baseline valida a hipótese H2 do artigo

---

## Comparação: antes vs depois da otimização

| Modelo | Métrica | Antes | Depois | Melhoria |
|--------|---------|-------|--------|----------|
| **MLP** | Recall (detectar inadimplentes) | 50% | **80%** | +30 pp |
| **MLP** | F1-Score | 0,56 | **0,60** | +7% |
| **MLP** | Acurácia | 76% | 68% | -8 pp* |
| **Baseline** | F1-Score | 0,59 | **0,61** | +3% |

\* *A queda de acurácia é esperada: o modelo passou a priorizar detectar inadimplentes (recall), aceitando mais falsos positivos — decisão correta para gestão de crédito.*

**Melhor arquitetura encontrada:** camadas `(64, 32)`, ativação `tanh`, alpha `0.1`, learning rate `0.003` adaptativo.

Relatório completo da otimização: `outputs/tuning_report.json`

---

| Hipótese | Validação |
|----------|-----------|
| **H1** — MLP atinge desempenho satisfatório | Verificar F1-Score e acurácia no `metricas.json` |
| **H2** — MLP supera regressão logística | Campo `melhor_f1` e `hipotese_h2` no relatório |
| **H3** — Variáveis financeiras influenciam a predição | Análise qualitativa das features no artigo |

---

## Autores

- Mario Augusto de Miranda Braga
- Iago Pedro Silva

**Instituição:** Universidade de Uberaba (UNIUBE) — Sistemas de Informação  
**Disciplina:** Inteligência Artificial — Prof. Igor Junqueira — 2026/1

---

## Referências

- HAYKIN, Simon. *Redes neurais: princípios e prática*. 3. ed. Porto Alegre: Bookman, 2009.
- SEBRAE. *Pequenos negócios em números*. Brasília, 2023.
- SERASA EXPERIAN. *Indicadores de inadimplência no Brasil*. São Paulo, 2022.
- UCI Machine Learning Repository — German Credit Data (via OpenML).
