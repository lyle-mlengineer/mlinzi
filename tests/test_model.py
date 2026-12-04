import torch

from mlinzi.labels import NUM_CLASSES
from mlinzi.model import EMA, PRESETS, build_model, count_parameters, estimate_macs


def test_presets_scale_monotonically():
    counts = {name: count_parameters(build_model(name, n_classes=NUM_CLASSES)) for name in PRESETS}
    assert counts["mlinzi_xs"] < counts["mlinzi_s"] < counts["mlinzi_m"] < counts["mlinzi_l"]


def test_forward_shapes_and_ranges():
    model = build_model("mlinzi_s", n_classes=NUM_CLASSES)
    x = torch.randn(2, 64, 100)
    out = model(x)
    assert out["logits"].shape == (2, NUM_CLASSES)
    assert out["aux_logits"].shape == (2, 4)
    assert out["embedding"].shape == (2, model.cfg.embed_dim)
    prob = model.predict_proba(x)
    assert torch.all(prob >= 0) and torch.all(prob <= 1)


def test_forward_accepts_channel_dim():
    model = build_model("mlinzi_xs")
    assert model(torch.randn(1, 1, 64, 100))["logits"].shape[0] == 1


def test_backward_reaches_all_parameters():
    model = build_model("mlinzi_xs")
    out = model(torch.randn(2, 64, 100))
    (out["logits"].sum() + out["aux_logits"].sum()).backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"no gradient for {missing[:3]}"


def test_mac_count_is_positive_and_scales_with_width():
    small = estimate_macs(build_model("mlinzi_xs"), 64, 100)
    large = estimate_macs(build_model("mlinzi_m"), 64, 100)
    assert 0 < small < large


def test_build_from_dict_overrides():
    model = build_model({"name": "mlinzi_s", "embed_dim": 64, "dropout": 0.0}, n_classes=5)
    assert model.cfg.embed_dim == 64
    assert model.classifier.out_features == 5


def test_ema_tracks_weights():
    model = build_model("mlinzi_xs")
    ema = EMA(model, decay=0.5)
    before = ema.shadow["classifier.weight"].clone()
    with torch.no_grad():
        model.classifier.weight.add_(1.0)
    ema.update(model)
    assert not torch.allclose(before, ema.shadow["classifier.weight"])
    ema.store(model)
    ema.copy_to(model)
    assert torch.isfinite(model.classifier.weight).all()
    ema.restore(model)
