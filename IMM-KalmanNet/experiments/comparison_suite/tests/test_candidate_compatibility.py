"""Catch numerical changes or import side effects introduced by reorganization."""
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import BASE, load, observation
from candidates.joint_qr.adapter import build
from candidate_jointqr import build as compatibility_build


def test_old_and_new_factory_paths_are_the_same_function():
    assert compatibility_build is build


def test_candidate_relocation_preserves_saved_prediction():
    torch.set_num_threads(1)
    spec, _, _, records, _ = load('rml', BASE)
    y = observation(records[0], spec, 81000)
    model = build(ROOT / 'references/joint_qr/models/rml_seed17/weights.pt', spec)
    expected = np.load(ROOT / 'references/joint_qr/evaluation/rml_seed17/example.npz')['Joint_QR']
    # A prefix must match the saved full trajectory exactly: no future dependence.
    np.testing.assert_array_equal(model(y[:45]), expected[:45])
    np.testing.assert_array_equal(model(y[:45]), expected[:45])


def test_dataset_import_does_not_disable_cuda_methods():
    original_tensor, original_module = torch.Tensor.cuda, torch.nn.Module.cuda
    load('rml', BASE)
    assert torch.Tensor.cuda is original_tensor
    assert torch.nn.Module.cuda is original_module
