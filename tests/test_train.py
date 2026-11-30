"""Tests for the training wrapper: a tiny end-to-end run through upstream's loop."""

import contextlib
import io

import numpy as np
import pytest
import torch

from xai_orbits import train as T
from xai_orbits.upstream import gen, model_cv


@pytest.fixture(scope="module")
def tiny_data(tmp_path_factory):
    """60 orbits from the upstream generator, in upstream's on-disk format."""
    out = tmp_path_factory.mktemp("tiny_train")
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate_and_save_dataset(num_trajectories=60, output_dir=str(out), chunk_size=10_000)
    return out


def _config(tiny_data, block_size, **kw):
    return T.TrainConfig(block_size=block_size, seed=1, num_trajectories=30, n_steps=4,
                         prob_freq=10**9, data_dir=str(tiny_data), **kw)


@pytest.mark.parametrize("block_size,windows,in_len,tg_len", [(2, 30 * 50, 2, 1), (100, 30, 99, 99)])
def test_prepare_data_matches_upstream_layout(tiny_data, block_size, windows, in_len, tg_len):
    d = T.prepare_data(_config(tiny_data, block_size))
    assert d["train_inputs"].shape == (windows, in_len, 2)
    assert d["train_targets"].shape == (windows, tg_len, 2)
    assert d["train_trajectories"].shape == d["test_trajectories"].shape == (30, 100, 2)
    assert len(d["train_params"]) == len(d["test_params"]) == 30
    # Train and test orbits are different orbits.
    assert not np.array_equal(d["train_trajectories"][0], d["test_trajectories"][0])
    if block_size == 100:
        assert torch.equal(d["train_inputs"][:, 1:], d["train_targets"][:, :-1])


def test_batch_size_follows_upstream_rule():
    assert T.TrainConfig(block_size=2, seed=1).batch_size == 6400
    assert T.TrainConfig(block_size=100, seed=1).batch_size == 128


def test_init_depends_only_on_seed():
    a = T.build_model(2, init_seed=7)
    torch.manual_seed(123)
    torch.rand(10)
    b = T.build_model(2, init_seed=7)
    c = T.build_model(2, init_seed=8)
    sa, sb, sc = a.state_dict(), b.state_dict(), c.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert not all(torch.equal(sa[k], sc[k]) for k in sa)


def test_config_snapshot_survives_later_models():
    m2 = T.build_model(2, init_seed=0)
    T.build_model(100, n_embd=16, init_seed=0)
    assert m2.config.block_size == 2 and m2.config.n_embd == 32
    assert isinstance(m2.config, model_cv.GPTConfigCV)
    out, _ = m2.forward(torch.zeros(3, 2, 2), None)
    assert out.shape == (3, 2, 2)
    with pytest.raises(AssertionError):
        m2.forward(torch.zeros(3, 5, 2), None)  # longer than its own context


@pytest.mark.parametrize("block_size", [2, 100])
def test_tiny_training_run_checkpoint_roundtrip(tiny_data, tmp_path, block_size):
    cfg = _config(tiny_data, block_size)
    with contextlib.redirect_stdout(io.StringIO()):
        model, metrics = T.train(cfg, log=lambda m: None)
    assert np.isfinite(metrics["final_train_loss"]) and np.isfinite(metrics["clean_test_mse"])
    assert metrics["wall_time_seconds"] > 0
    assert len(metrics["upstream_in_training_evals"]) == 1  # upstream always evaluates at step 0
    ev = metrics["upstream_in_training_evals"][0]
    assert "Fx" in ev["force_probes_in_sample_best_layer"]
    assert "a" in ev["geometry_probes_in_sample_best_layer"]

    path = tmp_path / "m.pt"
    T.save_checkpoint(path, model, cfg, metrics, trained=True)
    loaded, ckpt = T.load_model(path)
    assert ckpt["trained"] and ckpt["train_config"]["block_size"] == block_size
    assert ckpt["model_config"]["block_size"] == block_size
    assert ckpt["final_train_loss"] == metrics["final_train_loss"]
    x = torch.randn(4, min(block_size, 99), 2)
    model.eval()
    with torch.no_grad():
        assert torch.equal(model.forward(x, None)[0], loaded.forward(x, None)[0])


def test_training_is_reproducible(tiny_data):
    cfg = _config(tiny_data, 2)
    with contextlib.redirect_stdout(io.StringIO()):
        m1, _ = T.train(cfg, log=lambda m: None)
        m2, _ = T.train(cfg, log=lambda m: None)
    s1, s2 = m1.state_dict(), m2.state_dict()
    assert all(torch.equal(s1[k], s2[k]) for k in s1)


def test_upstream_device_is_restored():
    before = T.kcb.device
    with T.upstream_device("cpu"):
        assert T.kcb.device == torch.device("cpu")
    assert T.kcb.device == before
