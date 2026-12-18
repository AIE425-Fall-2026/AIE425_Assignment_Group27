# Name: Ahmed Elsayed Elshenawy | Student ID: 222100036
# Track C — Section 2, Part 1: User-Based Collaborative Filtering

from pathlib import Path

SEED = 425
BASE = Path(__file__).resolve().parent
DATASET_DIR = BASE.parents[1] / "dataset"
SPLITS = BASE / "results" / "splits"
OUT = BASE.parents[1] / "results" / "section2_part1"
SPLITS.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

DATA_FILE = None
RATING_MIN, RATING_MAX = 0.5, 5.0
MIN_COMMON = 2
N_TARGETS = 30
TOP_K = 10
BETAS = [5, 10, 20, 40]
KS = [5, 10, 20, 40]
METHODS = {
    "raw_cosine": ("raw", "raw"),
    "mean_centered_cosine": ("mc", "offset"),
    "pearson": ("pearson", "offset"),
}
LOG = []

def say(text=""):
    print(text)
    LOG.append(str(text))
