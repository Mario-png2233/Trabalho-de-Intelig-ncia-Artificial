"""
Configurações centralizadas do projeto.

Mantém caminhos, hiperparâmetros e nomes de arquivos em um único lugar
para facilitar manutenção e reprodutibilidade do treinamento.
"""
from pathlib import Path

# Diretório raiz do projeto (pasta acima de src/)
BASE_DIR = Path(__file__).resolve().parent.parent

# Pastas de artefatos gerados pelo treinamento
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Arquivos persistidos após o treinamento
MLP_MODEL_PATH = MODELS_DIR / "mlp_inadimplencia.pkl"
LOGISTIC_MODEL_PATH = MODELS_DIR / "logistic_baseline.pkl"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"
METRICS_PATH = OUTPUTS_DIR / "metricas.json"
TUNING_REPORT_PATH = OUTPUTS_DIR / "tuning_report.json"
THRESHOLD_PATH = MODELS_DIR / "decision_threshold.json"
FEATURE_NAMES_PATH = MODELS_DIR / "feature_names.json"

# Dataset real: German Credit (UCI) — base clássica de análise de crédito
OPENML_DATASET = "credit-g"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Hiperparâmetros padrão da MLP (usados se tuning estiver desativado)
MLP_HIDDEN_LAYERS = (64, 32)
MLP_ACTIVATION = "relu"
MLP_MAX_ITER = 800
MLP_LEARNING_RATE_INIT = 0.001

# Configurações do tuning avançado (RandomizedSearchCV)
TUNING_CV_FOLDS = 5
TUNING_N_ITER_MLP = 400          # ~400 x 5 folds = 2000 treinos (~10-15 min)
TUNING_N_ITER_LOGISTIC = 40
TUNING_SCORING = "f1"
TUNING_REFINE_GRID = True        # segunda passada focada nos melhores params
