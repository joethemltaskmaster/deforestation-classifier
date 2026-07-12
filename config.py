"""Central configuration: paths, constants, and tunable settings.

Every "magic number" from the original notebook (image size, split ratios,
learning rate, epoch count, save paths) lives here so the rest of the
codebase never hard-codes it.
"""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ASSETS_DIR = BASE_DIR / "assets"

DATA_DIR.mkdir(exist_ok=True)
ARTIFACTS_DIR.mkdir(exist_ok=True)

MODEL_FILENAME = "eurosat_resnet50.pth"
MODEL_SAVE_PATH = ARTIFACTS_DIR / MODEL_FILENAME
TRAINING_HISTORY_PATH = ARTIFACTS_DIR / "training_history.json"
EVALUATION_PATH = ARTIFACTS_DIR / "test_evaluation.json"

# --------------------------------------------------------------------------- #
# Image preprocessing (must stay identical between training and inference)
# --------------------------------------------------------------------------- #
IMAGE_SIZE = 64  # EuroSAT tiles are natively 64x64
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# --------------------------------------------------------------------------- #
# Dataset splitting
# --------------------------------------------------------------------------- #
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
# TEST_SPLIT is whatever remains (0.15), computed at split time.

# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
RANDOM_SEED = 42
BATCH_SIZE = 32
NUM_EPOCHS = 10
LEARNING_RATE = 0.001

# --------------------------------------------------------------------------- #
# App / UI
# --------------------------------------------------------------------------- #
APP_TITLE = "Satellite Intelligence: Deforestation & Land-Cover Classifier"
APP_ICON = "🛰️"

# Short, human-readable descriptions of the 10 EuroSAT classes, framed for a
# land-cover / deforestation-monitoring audience.
EUROSAT_CLASS_DESCRIPTIONS = {
    "AnnualCrop": "Seasonal cropland.",
    "Forest": "Forested land — the key class for deforestation tracking.",
    "HerbaceousVegetation": "Natural grassland or shrubland.",
    "Highway": "Roads and highways.",
    "Industrial": "Industrial buildings and facilities.",
    "Pasture": "Grazing land.",
    "PermanentCrop": "Orchards, vineyards, and other permanent crops.",
    "Residential": "Residential buildings.",
    "River": "Rivers and waterways.",
    "SeaLake": "Sea or lake water bodies.",
}

# Classes counted as "forest" when computing batch-level forest coverage.
FOREST_CLASSES = {"Forest"}
