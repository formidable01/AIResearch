from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Local research model
RESEARCH_MODEL = (
    "mlx-community/Qwen3-4B-Instruct-2507-4bit"
)

# Student model will be selected separately
STUDENT_MODEL = None

# Project directories
DATA_DIR = ROOT / "datasets"
EXPERIMENT_DIR = ROOT / "experiments"
MODEL_DIR = ROOT / "models"
REGISTRY_DIR = ROOT / "registry"

DATABASE = REGISTRY_DIR / "model_history.db"

# Initial experimental constraints
MAX_TRAINING_EXAMPLES = 500
MAX_EXPERIMENTS_PER_CYCLE = 3
MAX_CONTEXT_LENGTH = 4096
