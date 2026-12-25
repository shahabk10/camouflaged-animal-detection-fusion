import numpy as np
import pytest
from camouflage_fusion import fuse, DEFAULT_THRESHOLD, FUSION_WEIGHTS

def test_equal_weight_fusion():
    assert fuse(0.8, 0.4, 0.5) == pytest.approx(0.6)

def test_weight_extremes():
    assert fuse(0.8, 0.4, 1.0) == pytest.approx(0.8)
    assert fuse(0.8, 0.4, 0.0) == pytest.approx(0.4)

def test_array_fusion_and_threshold():
    out = fuse(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    assert list(out >= DEFAULT_THRESHOLD) == [True, True]

def test_invalid_weight():
    with pytest.raises(ValueError):
        fuse(0.5, 0.5, 1.5)

def test_sweep_weights():
    assert FUSION_WEIGHTS == [0.5, 0.6, 0.7, 0.8, 0.9]
