"""Which trained files the live forecast uses, and whether they still fit the code."""

from importlib.metadata import version
from typing import Dict

# Bump when features or model classes change in a way that makes old files wrong.
MODEL_SCHEMA = 2

ONSET_MODEL = "LogisticRegression_KyivOnly"
CONTINUATION_MODEL = "ContinuationLogistic_KyivOnly"

ONSET_FILE = "onset_model.joblib"
CONTINUATION_FILE = "continuation_model.joblib"
CLIMATOLOGY_FILE = "climatology_baseline.joblib"
ROLLING_FILE = "rolling_climatology_baseline.joblib"
PERSISTENCE_FILE = "persistence_baseline.joblib"

# Live models use Kyiv data only: the neighbor dataset arrives hours late, so a model trained
# on complete neighbor data would see a different world at serving time.
SERVED_MODEL_FILES: Dict[str, str] = {
    ONSET_MODEL: ONSET_FILE,
    CONTINUATION_MODEL: CONTINUATION_FILE,
    "Climatology": CLIMATOLOGY_FILE,
    "RollingClimatology": ROLLING_FILE,
    "Persistence": PERSISTENCE_FILE,
}


def library_versions() -> Dict[str, str]:
    """Versions that decide whether a pickled model can be loaded safely."""
    return {name: version(name) for name in ("scikit-learn", "numpy", "pandas")}
