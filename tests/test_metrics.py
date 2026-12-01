import numpy as np
import pytest
from evaluation.metrics import evaluate_lfc, evaluate_context_effects, validate_prediction_ids


def test_perfect_prediction():
    y=np.arange(24,dtype=float).reshape(2,3,4)
    assert evaluate_lfc(y,y)["rmse"]==0
    assert all(r['delta_rmse']==0 for r in evaluate_context_effects(y,y).values())


def test_constant_predictions_have_undefined_correlations():
    y=np.arange(24,dtype=float).reshape(2,3,4)
    pred=np.zeros_like(y)
    assert np.isnan(evaluate_lfc(y,pred)["pearson_pooled"])
    assert np.isnan(evaluate_context_effects(y,pred)["Stim48hr"]["delta_pearson_pooled"])


def test_delta_cancels_common_offsets():
    y=np.arange(24,dtype=float).reshape(2,3,4)
    pred=y+15  # Overall LFC error, but exact predicted condition change.
    assert evaluate_lfc(y,pred)['rmse']==15
    assert evaluate_context_effects(y,pred)['Stim48hr']['delta_rmse']==0


def test_invalid_shapes_weights_and_values():
    y=np.ones((2,3,4))
    with pytest.raises(ValueError):evaluate_lfc(y,np.ones((3,2,4)))
    with pytest.raises(ValueError):evaluate_lfc(y,y,se=np.zeros_like(y))
    with pytest.raises(ValueError):evaluate_lfc(y,np.full_like(y,np.nan))


def test_ids_must_be_in_exact_order():
    class B:
        target_ids=('A','B'); conditions=('Rest','Stim8hr','Stim48hr'); gene_ids=('G1','G2')
    with pytest.raises(ValueError):
        validate_prediction_ids(['B','A'], B.conditions, B.gene_ids, B)
