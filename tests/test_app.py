import io
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from PIL import Image

import app as web
import model_api
from food_model import FoodModel

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["chikki", "lassi", "naan"]


def png(size=40) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (size, size), (200, 120, 40)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def recognizer(tiny_config, tmp_path):
    torch.manual_seed(0)
    table = json.loads((ROOT / "data" / "nutrition" / "nutrition_db.json").read_text(encoding="utf-8"))
    (tmp_path / "nutrition.json").write_text(json.dumps({c: table[c] for c in CLASSES}))
    return model_api.DishRecognizer(nutrition_path=tmp_path / "nutrition.json", device="cpu", ood_threshold=0.0,
                                    model=FoodModel(n_dish=3, config=tiny_config),
                                    info={"classes": CLASSES, "img_size": 28, "temperature": 0.5, "test_top1": 0.9})


@pytest.fixture
def client(recognizer, tmp_path, monkeypatch):
    monkeypatch.setattr(web, "get_recognizer", lambda: recognizer)
    monkeypatch.setattr(web, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(web, "HISTORY_FILE", tmp_path / "history.json")
    return web.app.test_client()


def test_probabilities_use_the_saved_temperature(recognizer):
    result = recognizer.predict(png())
    x = recognizer.transform(Image.open(io.BytesIO(png())).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        expected = F.softmax(recognizer.model(x)[0] / 0.5, dim=1)[0]
    assert recognizer.t_val == 0.5
    assert [p["class"] for p in result["predictions"]] == [CLASSES[i] for i in expected.argsort(descending=True)]
    assert result["msp"] == pytest.approx(float(expected.max()), abs=1e-5)


def test_top_dish_comes_with_nutrition_and_allergens(recognizer):
    result = recognizer.predict(png())
    assert set(result["nutrition"]) == {"kcal", "carb", "protein", "fat"}
    assert [a["key"] for a in result["allergens"]] == ["peanuts", "dairy", "gluten"]
    assert all(a["code"] in {"red", "yellow", "green"} for a in result["allergens"])
    assert result["meta"]["diet"] in {"vegetarian", "non-vegetarian", "vegan"}


def test_low_confidence_photos_get_no_nutrition(recognizer):
    recognizer.ood_threshold = 1.0
    result = recognizer.predict(png())
    assert result["is_ood"] and result["nutrition"] is None and result["allergens"] is None


def test_predict_route_returns_the_result_and_records_history(client, tmp_path):
    r = client.post("/predict", data={"image": (io.BytesIO(png()), "dish.png")}, content_type="multipart/form-data")
    assert r.status_code == 200
    body = r.get_json()
    assert body["top"]["class"] in CLASSES and body["image_url"].startswith("/uploads/")
    assert client.get(body["image_url"]).status_code == 200
    assert client.get("/history").get_json()[0]["image_url"] == body["image_url"]


@pytest.mark.parametrize("data,name", [(b"not an image", "fake.png"), (b"hello", "notes.txt")])
def test_bad_uploads_are_rejected(client, tmp_path, data, name):
    r = client.post("/predict", data={"image": (io.BytesIO(data), name)}, content_type="multipart/form-data")
    assert r.status_code == 400 and "error" in r.get_json()
    assert not [p for p in tmp_path.iterdir() if p.suffix in {".png", ".txt"}]  # nothing left behind


def test_health_and_home_page(client):
    health = client.get("/health").get_json()
    assert health["ok"] and health["n_classes"] == 3 and health["temperature"] == 0.5
    assert client.get("/").status_code == 200
