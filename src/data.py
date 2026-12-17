import hashlib
import io
import urllib.request
import zipfile

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_FILE, DATA_SHA256, DATA_URL, PASS_MARK, SEED, TARGET, TEST_SHARE


def check_hash(content):
    if hashlib.sha256(content).hexdigest() != DATA_SHA256:
        raise ValueError("student-por.csv differs from the version used in this project")


def download():
    with urllib.request.urlopen(DATA_URL, timeout=60) as response:
        outer = zipfile.ZipFile(io.BytesIO(response.read()))
    inner = zipfile.ZipFile(io.BytesIO(outer.read("student.zip")))
    content = inner.read("student-por.csv")
    check_hash(content)
    DATA_FILE.parent.mkdir(exist_ok=True)
    DATA_FILE.write_bytes(content)


def load_raw():
    if not DATA_FILE.exists():
        download()
    check_hash(DATA_FILE.read_bytes())
    return pd.read_csv(DATA_FILE, sep=";")


def add_target(frame):
    labelled = frame.copy()
    labelled[TARGET] = (labelled["G3"] < PASS_MARK).astype(int)
    return labelled


def load_split():
    frame = add_target(load_raw())
    return train_test_split(
        frame, test_size=TEST_SHARE, stratify=frame[TARGET], random_state=SEED
    )
