import json
from pathlib import Path

import pytest

from dishes import COURSE_VOCAB, DIET_VOCAB

ROOT = Path(__file__).resolve().parents[1]
TABLE = json.loads((ROOT / "data" / "nutrition" / "nutrition_db.json").read_text(encoding="utf-8"))
MODEL = ROOT / "models" / "dinov2_large_lora.safetensors"


def test_every_dish_has_ranges_allergens_and_labels():
    assert len(TABLE) == 80
    for dish, entry in TABLE.items():
        for key in ("kcal", "carb", "protein", "fat"):
            v = entry[key]
            assert v["low"] <= v["point"] <= v["high"], (dish, key)
        assert set(entry["allergens"]) == {"peanuts", "dairy", "gluten"}
        assert set(entry["allergens"].values()) <= {"red", "yellow", "green"}
        assert entry["diet"] in DIET_VOCAB and entry["course"] in COURSE_VOCAB, dish
        assert entry["region"] != "unknown", dish


@pytest.mark.skipif(not MODEL.exists(), reason="no model file")
def test_model_and_table_cover_the_same_dishes():
    from food_model import read_info

    assert read_info(MODEL)["classes"] == sorted(TABLE)
