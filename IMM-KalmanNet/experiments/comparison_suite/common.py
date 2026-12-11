"""Self-contained inputs/metrics. Contain legacy source import side effects."""
import sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'reference_code'))
_tensor_cuda,_module_cuda=torch.Tensor.cuda,torch.nn.Module.cuda
try:
    from joint_qr_bench.data import load as _load
    from revision.run_benchmark import observation
    from revision.metrics import trajectory_metrics
finally:
    torch.Tensor.cuda,torch.nn.Module.cuda=_tensor_cuda,_module_cuda
BASE=ROOT/'inputs/previous'
def load(*args,**kwargs):
    # Historical data helpers import a CPU-only plotting script; do not let its
    # old global .cuda monkeypatch escape into new candidate models.
    try:return _load(*args,**kwargs)
    finally:torch.Tensor.cuda,torch.nn.Module.cuda=_tensor_cuda,_module_cuda
