from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "student-por.csv"
RESULTS = ROOT / "results"

DATA_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
DATA_SHA256 = "a7594a11d7771c0efe1a740824e0e833da9c4cad07c39a9766a874575563fb3f"

SEED = 42
TEST_SHARE = 0.25
FOLDS = 5
REPEATS = 10

PASS_MARK = 10
TARGET = "at_risk"
GROUPS = ["sex", "school", "address"]
MIN_FAILURES_PER_GROUP = 30

MAIN_FEATURE_SET = "background"
