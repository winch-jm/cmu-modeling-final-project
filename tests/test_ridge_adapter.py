import numpy as np
import pytest
from evaluation.ridge_adapter import pca_train_only, run_ridge
from evaluation.data_utils import BenchmarkData


def test_pca_fit_ignores_heldout_values():
    r=np.random.default_rng(12)
    tr=r.normal(size=(16,32))
    va=r.normal(size=(4,32))
    a,b=pca_train_only(tr,va,4)
    a2,b2=pca_train_only(tr,va+100,4)
    assert np.allclose(a,a2)
    assert not np.allclose(b,b2)
    assert np.allclose(a.mean(0),0,atol=1e-8)
    assert np.allclose(a.std(0),1,atol=1e-8)


def test_invalid_pca_components():
    with pytest.raises(ValueError,match='n_components'):
        pca_train_only(np.ones((3,8)),np.ones((1,8)),3)


def test_end_to_end_synthetic():
    rng=np.random.default_rng(1)
    ntr,nva,c,g,d=12,4,3,6,15
    T=('Rest','Stim8hr','Stim48hr')
    G=tuple('GENE'+str(i) for i in range(g))
    E=rng.normal(size=(ntr+nva,d))
    Y=np.einsum('pd,cdg->pcg',E,rng.normal(size=(c,d,g))) + rng.normal(scale=0.1,size=(ntr+nva,c,g))
    tr=BenchmarkData('train',tuple('TR'+str(i) for i in range(ntr)),T,G,Y[:ntr],np.ones((ntr,c,g)),E[:ntr])
    va=BenchmarkData('validation',tuple('VA'+str(i) for i in range(nva)),T,G,Y[ntr:],np.ones((nva,c,g)),E[ntr:])
    preds,metrics,meta=run_ridge(tr,va,n_components=3,folds=3,alphas=[1.,10.])
    assert preds['embedding_ridge'].shape==(nva,c,g)
    assert len(metrics)==9
    assert meta['alpha_chosen'] in [1.,10.]
    assert meta['test_labels_accessed'] is False
