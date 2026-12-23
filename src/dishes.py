"""Diet, course and region for each dish, from the Indian Food 101 table (Kaggle nehaprabhavalkar/indian-food-101)."""
from __future__ import annotations

from pathlib import Path

DIET_VOCAB = ["vegan", "vegetarian", "non-vegetarian"]
COURSE_VOCAB = ["main course", "starter", "snack", "dessert"]


def parse_diet(value) -> int:
    s = str(value).lower()
    if "non" in s:
        return DIET_VOCAB.index("non-vegetarian")
    if "vegan" in s:
        return DIET_VOCAB.index("vegan")
    if "veg" in s:
        return DIET_VOCAB.index("vegetarian")
    return -100


def parse_course(value) -> int:
    s = str(value).lower()
    for i, k in enumerate(COURSE_VOCAB):
        if k.split()[0] in s:
            return i
    return -100


def dish_metadata(classes: list[str], csv_path: str | Path) -> dict[str, dict]:
    """Diet, course and region for each class from the Indian Food 101 table.

    Class folders use underscores ("aloo_gobi") and the table uses spaces ("Aloo gobi"). The notebook compared
    them directly and then fell back to the first row containing the first five letters, which gave 7 classes
    another dish's labels (chicken tikka got butter chicken's) and 15 none. Here a class only takes a row with
    exactly its name.
    """
    import pandas as pd

    table = pd.read_csv(csv_path)
    rows = {str(n).lower().strip(): r for n, r in zip(table["name"], table.to_dict("records"))}
    out = {}
    for c in classes:
        r = rows.get(c.replace("_", " ").lower())
        if r is None:
            out[c] = {"diet": -100, "course": -100, "region": "unknown", "matched": None}
            continue
        region = str(r.get("region") or "").strip()
        out[c] = {"diet": parse_diet(r.get("diet")), "course": parse_course(r.get("course")),
                  "region": region if region and region != "-1" and region.lower() != "nan" else "unknown",
                  "matched": r["name"]}
    return out
