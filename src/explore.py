import pandas as pd

from src.config import GROUPS, RESULTS, TARGET
from src.data import add_target, load_raw


def summarise_groups(frame):
    rows = []
    for attribute in GROUPS:
        for value, part in frame.groupby(attribute):
            rows.append({
                "attribute": attribute,
                "group": value,
                "students": len(part),
                "failed": int(part[TARGET].sum()),
                "failure_rate": part[TARGET].mean(),
            })
    return pd.DataFrame(rows)


def run():
    frame = add_target(load_raw())
    overview = pd.DataFrame([{
        "students": len(frame),
        "columns": frame.shape[1] - 1,
        "missing_values": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "failed": int(frame[TARGET].sum()),
        "failure_rate": frame[TARGET].mean(),
        "final_grade_zero": int((frame["G3"] == 0).sum()),
        "corr_G1_G3": frame["G1"].corr(frame["G3"]),
        "corr_G2_G3": frame["G2"].corr(frame["G3"]),
    }])
    overview.to_csv(RESULTS / "data_overview.csv", index=False)
    summarise_groups(frame).to_csv(RESULTS / "data_groups.csv", index=False)
    frame["G3"].value_counts().sort_index().rename_axis("G3").rename("students").to_csv(
        RESULTS / "grade_distribution.csv"
    )
    frame.describe().T.to_csv(RESULTS / "numeric_summary.csv")
