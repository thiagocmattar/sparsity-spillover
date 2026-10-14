"""Dispatch to unchanged, previously executed OL1 and L1N scientific boundaries."""
from frozen import load_optimizer_boundary

_OL1 = load_optimizer_boundary(71)
_L1N = load_optimizer_boundary(73)
DynamicLossScaler = _L1N.DynamicLossScaler
build_recipe_adamw = _L1N.build_recipe_adamw
recipe_learning_rate = _L1N.recipe_learning_rate
recipe_attention_context = _L1N.recipe_attention_context
_expected_pressure_capture_names = _L1N._expected_pressure_capture_names
_capture_names_sha256 = _L1N._capture_names_sha256


def run_recipe_boundary(**kwargs):
    pressure = kwargs["pressure"]
    if pressure.method == "orthogonal_l1":
        return _OL1.run_recipe_boundary(**kwargs)
    if pressure.method == "l1_naive":
        return _L1N.run_recipe_boundary(**kwargs)
    raise ValueError("Run075 requires OL1 or L1N pressure")
