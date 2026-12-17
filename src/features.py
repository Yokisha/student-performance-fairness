from src.config import GROUPS

NUMERIC = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
    "freetime", "goout", "Dalc", "Walc", "health",
]
CATEGORICAL = [
    "school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob", "reason",
    "guardian", "schoolsup", "famsup", "paid", "activities", "nursery", "higher",
    "internet", "romantic",
]
BACKGROUND = NUMERIC + CATEGORICAL

FEATURE_SETS = {
    "background": BACKGROUND,
    "background_without_groups": [c for c in BACKGROUND if c not in GROUPS],
    "background_absences": BACKGROUND + ["absences"],
    "background_absences_G1": BACKGROUND + ["absences", "G1"],
    "background_absences_G1_G2": BACKGROUND + ["absences", "G1", "G2"],
}


def split_by_type(columns):
    categorical = [c for c in columns if c in CATEGORICAL]
    numeric = [c for c in columns if c not in CATEGORICAL]
    return numeric, categorical
