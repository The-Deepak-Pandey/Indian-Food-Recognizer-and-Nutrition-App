import torch
from PIL import Image

from dishes import COURSE_VOCAB, DIET_VOCAB, dish_metadata
from food_data import make_splits, mixup_cutmix

CSV = """name,ingredients,diet,prep_time,cook_time,flavor_profile,course,state,region
Aloo gobi,"potato, cauliflower",vegetarian,10,20,spicy,main course,Punjab,North
Butter chicken,"chicken, butter",non vegetarian,10,20,spicy,main course,Punjab,North
Chicken tikka masala,"chicken, cream",non vegetarian,10,20,spicy,main course,Punjab,-1
Gulab jamun,"milk powder, sugar",vegetarian,15,40,sweet,dessert,West Bengal,East
"""


def test_classes_take_only_their_own_row(tmp_path):
    (tmp_path / "food.csv").write_text(CSV)
    meta = dish_metadata(["aloo_gobi", "chicken_tikka", "chicken_tikka_masala", "gulab_jamun"], tmp_path / "food.csv")
    assert meta["aloo_gobi"] == {"diet": DIET_VOCAB.index("vegetarian"), "course": COURSE_VOCAB.index("main course"),
                                 "region": "North", "matched": "Aloo gobi"}
    # The notebook's five-letter fallback gave chicken tikka the butter chicken row
    assert meta["chicken_tikka"]["matched"] is None and meta["chicken_tikka"]["diet"] == -100
    assert meta["chicken_tikka_masala"]["diet"] == DIET_VOCAB.index("non-vegetarian")
    assert meta["chicken_tikka_masala"]["region"] == "unknown"
    assert meta["gulab_jamun"]["course"] == COURSE_VOCAB.index("dessert")


def test_split_is_80_10_10_per_class_and_repeatable(tmp_path):
    for c in ("b_dish", "a_dish"):
        (tmp_path / c).mkdir()
        for i in range(20):
            Image.new("RGB", (4, 4)).save(tmp_path / c / f"{i:02d}.jpg")
    first, second = make_splits(tmp_path), make_splits(tmp_path)
    assert first == second and first["classes"] == ["a_dish", "b_dish"]
    assert [len(first[s]) for s in ("train", "val", "test")] == [32, 4, 4]
    paths = [r["path"] for s in ("train", "val", "test") for r in first[s]]
    assert len(set(paths)) == 40


def test_mixed_batches_drop_diet_and_course_labels():
    torch.manual_seed(0)
    x, y = torch.randn(4, 3, 8, 8), torch.arange(4)
    diet, course = torch.zeros(4, dtype=torch.long), torch.ones(4, dtype=torch.long)
    for _ in range(20):
        mx, (ya, yb, lam), d, c = mixup_cutmix(x.clone(), y, diet, course)
        assert mx.shape == x.shape and 0 <= lam <= 1
        if lam == 1.0 and torch.equal(ya, yb):
            assert torch.equal(d, diet)
        else:
            assert (d == -100).all() and (c == -100).all()
