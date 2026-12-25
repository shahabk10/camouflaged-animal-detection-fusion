import numpy as np
from camouflage_fusion import counts, prf

def test_perfect_prediction():
    gt = np.array([[1, 0], [0, 1]], dtype=np.uint8)
    tp, fp, fn = counts(gt.astype(float), gt, 0.45)
    assert (tp, fp, fn) == (2, 0, 0)
    assert prf(tp, fp, fn) == (1.0, 1.0, 1.0, 1.0)

def test_partial_overlap():
    gt = np.array([[1, 1], [0, 0]], dtype=np.uint8)
    prob = np.array([[0.9, 0.1], [0.8, 0.1]])
    tp, fp, fn = counts(prob, gt, 0.45)
    assert (tp, fp, fn) == (1, 1, 1)
    p, r, f1, iou = prf(tp, fp, fn)
    assert p == r == f1 == 0.5 and abs(iou - 1/3) < 1e-9

def test_empty_masks():
    assert prf(0, 0, 0) == (1.0, 1.0, 1.0, 1.0)
