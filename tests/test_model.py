import torch

from food_model import FoodModel, is_trained, load_model, read_info, save_trained


def test_outputs_have_one_score_per_class(tiny_config):
    model = FoodModel(n_dish=5, config=tiny_config).eval()
    dish, diet, course = model(torch.randn(2, 3, 28, 28))
    assert dish.shape == (2, 5) and diet.shape == (2, 3) and course.shape == (2, 4)


def test_only_lora_pooling_and_heads_are_trained(tiny_config):
    model = FoodModel(n_dish=5, config=tiny_config)
    trained = [n for n, p in model.named_parameters() if p.requires_grad]
    assert all(is_trained(n) for n in trained)
    assert any("lora_A" in n for n in trained) and any(n.startswith("pool.") for n in trained)
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    assert frozen and not any(is_trained(n) for n in frozen)


def test_saved_file_rebuilds_the_same_model(tiny_config, tmp_path):
    torch.manual_seed(0)
    model = FoodModel(n_dish=5, config=tiny_config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if is_trained(name):
                p.normal_(0, 0.1)  # LoRA's B starts at zero, which would make the test too easy
    info = {"classes": list("abcde"), "backbone": "dinov2_large", "img_size": 28, "temperature": 0.7}
    save_trained(model, tmp_path / "m.safetensors", info)
    assert read_info(tmp_path / "m.safetensors") == info

    torch.manual_seed(0)  # the frozen weights come from the seed here, and from Hugging Face in real use
    loaded, loaded_info = load_model(tmp_path / "m.safetensors", config=tiny_config)
    x = torch.randn(3, 3, 28, 28)
    with torch.no_grad():
        assert torch.allclose(loaded(x)[0], model(x)[0], atol=2e-3)
    assert loaded_info["temperature"] == 0.7 and not loaded.training


def test_full_notebook_checkpoint_still_loads(tiny_config, tmp_path):
    model = FoodModel(n_dish=5, config=tiny_config).eval()
    torch.save({"model": model.state_dict(), "classes": list("abcde"), "backbone": "dinov2_large",
                "img_size": 28, "val_top1": 0.5, "epoch": 3}, tmp_path / "full.pt")
    loaded, info = load_model(tmp_path / "full.pt", config=tiny_config)
    x = torch.randn(1, 3, 28, 28)
    with torch.no_grad():
        assert torch.allclose(loaded(x)[0], model(x)[0])
    assert info["classes"] == list("abcde") and info["temperature"] == 1.0


def test_checkpoint_from_transformers_4_loads(tiny_config, tmp_path):
    """Transformers 4 called the attention layers query, key, value and output.dense."""
    model = FoodModel(n_dish=5, config=tiny_config).eval()
    old_names = {}
    for k, v in model.state_dict().items():
        for new, old in ((".attention.q_proj.", ".attention.attention.query."),
                         (".attention.k_proj.", ".attention.attention.key."),
                         (".attention.v_proj.", ".attention.attention.value."),
                         (".attention.o_proj.", ".attention.output.dense.")):
            k = k.replace(new, old)
        old_names[k] = v
    assert any(".attention.attention.query." in k for k in old_names)
    torch.save({"model": old_names, "classes": list("abcde")}, tmp_path / "old.pt")
    loaded, _ = load_model(tmp_path / "old.pt", config=tiny_config)
    x = torch.randn(1, 3, 28, 28)
    with torch.no_grad():
        assert torch.allclose(loaded(x)[0], model(x)[0])
