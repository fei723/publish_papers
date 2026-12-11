import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from revision.metrics import trajectory_metrics


def test_constant_error_does_not_increase_with_trajectory_length():
    for length in [10, 1200]:
        x=np.zeros((length,2));y=np.tile([.2,.3],(length,1))
        m=trajectory_metrics(x,y)
        assert m['rmse_x_m']==pytest.approx(.2)
        assert m['rmse_position_m']==pytest.approx(np.hypot(.2,.3))
        assert m['legacy_l2_x_m']==pytest.approx(.2*np.sqrt(length))


def test_noiseless_initialization_is_excluded_symmetrically():
    x=np.zeros((10,2));y=np.ones((10,2));y[:2]=0
    assert trajectory_metrics(x,y,2)['rmse_x_m']==pytest.approx(1)
    with pytest.raises(ValueError):trajectory_metrics(x,y,10)
