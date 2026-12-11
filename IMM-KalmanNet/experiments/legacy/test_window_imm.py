import numpy as np
import pytest
import torch
from torch import nn

import window_imm as wi


def test_real_gru_backpropagates_to_earliest_frame():
    from function import GRUModelQ

    torch.manual_seed(7)
    net = GRUModelQ(4, 1, 16)
    sequence = torch.randn(2, 10, 4, requires_grad=True)
    net(sequence).square().sum().backward()
    assert torch.isfinite(sequence.grad).all()
    assert sequence.grad[:, 0].abs().sum() > 0


def test_windows_are_past_only_and_repeat_first_frame():
    x = np.arange(6.0)[:, None]
    result = wi.causal_windows(x, 3)
    np.testing.assert_array_equal(result[0, :, 0], [0, 0, 0])
    np.testing.assert_array_equal(result[3, :, 0], [1, 2, 3])
    changed = x.copy()
    changed[4:] = 999
    np.testing.assert_array_equal(wi.causal_windows(changed, 3)[:4], result[:4])
    np.testing.assert_array_equal(wi.causal_windows(x + 100, 3)[0, :, 0], [100] * 3)


def test_local_covariance_does_not_use_future_states():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 4))
    seg = np.ones(30, dtype=int)
    first = wi.q_targets(x, seg, "local")
    x[15:] += 100
    np.testing.assert_allclose(wi.q_targets(x, seg, "local")[:15], first[:15])
    assert np.linalg.eigvalsh(first).min() > 0


class SumHistory(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return x.sum(1) * self.weight


def test_streaming_cache_matches_training_window_and_isolated_networks():
    entry = dict(
        net=SumHistory(), window=3, mean=np.zeros(1), std=np.ones(1), scale=1.0
    )
    predictor = wi.Predictor({"Q": entry, "P0": entry})
    x = np.arange(1.0, 7.0)[:, None]
    actual = np.array([predictor("Q", row) for row in x])
    np.testing.assert_allclose(actual, wi.causal_windows(x, 3).sum(1))
    np.testing.assert_allclose(predictor("P0", [10]), [30])
    np.testing.assert_allclose(wi.Predictor({"Q": entry})("Q", [1]), [3])


def test_teacher_filter_initialization_causality_and_transition_records():
    y = np.column_stack([np.arange(30) * 0.01, np.zeros(30)])
    q = np.eye(4) * 1e-5
    first, u, features, labels = wi.filter_imm(y, q, collect=True)
    np.testing.assert_allclose(first[:2], wi.initial_states(y))
    np.testing.assert_allclose(u.sum(1), 1)
    changed = y.copy()
    changed[20:] += 10
    np.testing.assert_allclose(wi.filter_imm(changed, q)[0][:20], first[:20])
    assert all(len(value) == 28 for value in features.values())
    assert all(np.isfinite(value).all() for value in labels.values())
    assert np.linalg.norm(first[-1, [0, 2]] - y[-1]) < 0.02


def test_spd_projection_handles_indefinite_matrix():
    result = wi.spd(np.array([[-1.0, 3], [2, 1]]))
    np.testing.assert_allclose(result, result.T)
    assert np.linalg.eigvalsh(result).min() > 0
    with pytest.raises(FloatingPointError):
        wi.spd(np.full((2, 2), np.nan))


def test_network_weights_preserve_window_metadata(tmp_path):
    from function import GRUModelQ

    net = GRUModelQ(4, 1, 16).eval()
    bundle = {
        "Q": dict(net=net, window=10, mean=np.zeros(4), std=np.ones(4), scale=0.01)
    }
    path = tmp_path / "network.pt"
    wi.save_bundle(path, bundle, {"data_hashes": {"train": "abc"}})
    loaded, metadata = wi.load_bundle(path)
    assert loaded["Q"]["window"] == 10
    assert metadata["data_hashes"]["train"] == "abc"
    np.testing.assert_allclose(
        wi.Predictor(bundle)("Q", np.ones(4)), wi.Predictor(loaded)("Q", np.ones(4))
    )
