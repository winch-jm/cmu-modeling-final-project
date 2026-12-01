import os
import pytest
import numpy as np
from evaluation.data_utils import load_benchmark, CONDITIONS

DATA_DIR=os.environ.get('MODSIM_BENCHMARK_DIR')


def test_test_response_access_prohibited():
    with pytest.raises(ValueError, match='Held-out test'):
        load_benchmark('anything',split='test')


@pytest.mark.skipif(not DATA_DIR,reason='Set MODSIM_BENCHMARK_DIR to run integration test')
def test_benchmark_real_data():
    train=load_benchmark(DATA_DIR,split='train')
    validation=load_benchmark(DATA_DIR,split='validation')
    assert train.y.shape==(210,3,1500)
    assert validation.y.shape==(45,3,1500)
    assert train.target_embeddings.shape==(210,1536)
    assert validation.target_embeddings.shape==(45,1536)
    assert train.gene_ids==validation.gene_ids
    assert train.conditions==validation.conditions==CONDITIONS
    assert not set(train.target_ids)&set(validation.target_ids)
    assert np.isfinite(train.y).all() and np.isfinite(validation.y).all()
    assert (train.se>0).all() and (validation.se>0).all()
