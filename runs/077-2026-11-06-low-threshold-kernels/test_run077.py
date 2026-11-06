"""Independent mathematical and input-contract tests, no CUDA required."""
import importlib.util
from pathlib import Path
import sys
import numpy as np
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from policy import choose, candidates
from work import oracle
from runio import read, verify, record


@pytest.mark.parametrize("gm", [4, 8, 16])
@pytest.mark.parametrize("family", ["packed", "blocks", "c"])
def test_sparse_union_retains_all_surviving_products(gm, family):
    rng = np.random.default_rng(1234)
    x = rng.normal(size=(32, 64))
    x[rng.random(x.shape) > .08] = 0
    x[0, -1] = 1
    w = rng.normal(size=(64, 17))
    result = oracle(x, gm, family, n=17, bn=32)
    actual = np.zeros((32, 17))
    for g, indices in enumerate(result["indices"]):
        features = indices if family in ("packed", "c") else [b*16+j for b in indices for j in range(16)]
        actual[g*gm:(g+1)*gm] = x[g*gm:(g+1)*gm][:, features] @ w[features]
    np.testing.assert_allclose(actual, x @ w, atol=1e-12)
    assert result["logical_nonzero_products"] == np.count_nonzero(x) * 17
    assert result["padded_tensorcore_product_positions"] <= result["same_tiling_dense_product_positions"]


@pytest.mark.parametrize("family", ["packed", "blocks"])
def test_empty_dense_and_no_skip_accounting(family):
    zero = oracle(np.zeros((32, 64)), 8, family)
    assert zero["padded_tensorcore_product_positions"] == 0
    dense = oracle(np.ones((32, 64)), 8, family)
    no_skip = oracle(np.zeros((32, 64)), 8, family, no_skip=True)
    assert dense["padded_tensorcore_product_positions"] == no_skip["padded_tensorcore_product_positions"]
    assert dense["row_padding_product_positions"] * 2 == dense["padded_tensorcore_product_positions"]


def cells(sparse_confirm=.9, sparse_valid=True):
    return [{"split": split, "metrics": {
        "dense_native": {"host_ms": 1., "qualified": True},
        "packed_m4_n64": {"host_ms": .8 if split == "development" else sparse_confirm,
                           "qualified": True if split == "development" else sparse_valid}}}
            for split in ("development", "confirmation") for _ in range(3)]


def test_confirmation_veto_and_numerical_failure():
    specs = [s for s in candidates() if s["id"] in ("dense_native", "packed_m4_n64")]
    assert choose(cells(), specs)["promoted"]
    assert choose(cells(1.1), specs)["selected"] == "dense_native"
    assert choose(cells(.8, False), specs)["selected"] == "dense_native"


def test_incomplete_or_invalid_dense_evidence_rejected():
    specs = candidates()
    with pytest.raises(ValueError):
        choose(cells()[:1], specs)
    rows = cells()
    rows[0]["metrics"]["dense_native"]["host_ms"] = float("nan")
    with pytest.raises(ValueError):
        choose(rows, specs)


def test_manifest_tampering_and_path_escape(tmp_path):
    path = tmp_path / "small.bin"
    path.write_bytes(b"original")
    row = record(path, tmp_path)
    assert verify(row, tmp_path) == path
    path.write_bytes(b"modified")
    with pytest.raises(ValueError):
        verify(row, tmp_path)
    with pytest.raises(ValueError):
        verify({**row, "path": "../small.bin"}, tmp_path)


def test_frozen_quality_and_validation_contract():
    cfg = read(HERE / "config.json")
    assert cfg["selection_thresholds"] == [0, .01, .05]
    assert cfg["numerical_bounds"]["validation_loss_atol"] == .001
    assert len(candidates()) <= 32
    assert len({s["id"] for s in candidates()}) == len(candidates())
