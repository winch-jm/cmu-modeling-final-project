from pathlib import Path
import os
import numpy as np
import pytest
from evaluation.data_utils import load_benchmark
from evaluation.prepare_final_panel import extract_response_embeddings, prepare_final_panel

DATA_DIR=os.environ.get('MODSIM_BENCHMARK_DIR')
SOURCE=os.environ.get('MODSIM_SCGENEPT_FILE')


def test_unknown_test_split_is_forbidden():
    with pytest.raises(ValueError,match='Held-out test'):
        load_benchmark('does-not-matter',split='test')


@pytest.mark.skipif(not (DATA_DIR and SOURCE),reason='Real benchmark and source paths not set')
def test_real_data_end_to_end(tmp_path):
    meta=prepare_final_panel(Path(DATA_DIR),Path(SOURCE),tmp_path)
    assert meta['response_gene_count_included']==1348
    assert meta['response_gene_count_excluded']==152
    with np.load(tmp_path/'train_model_inputs.npz',allow_pickle=False) as tr:
        with np.load(tmp_path/'validation_model_inputs.npz',allow_pickle=False) as va:
            assert tr['Y'].shape==(210,3,1348)
            assert va['Y'].shape==(45,3,1348)
            assert tr['Ep'].shape==(210,1536)
            assert va['Ep'].shape==(45,1536)
            assert tr['E'].shape==(1348,1536)
            assert np.array_equal(tr['E'],va['E'])
            assert np.array_equal(tr['genes'],va['genes'])
            assert not set(tr['perts']) & set(va['perts'])
            assert np.array_equal(tr['conds'],['Rest','Stim8hr','Stim48hr'])
            assert np.isfinite(tr['Y']).all() and (tr['S']>0).all()


@pytest.mark.skipif(not (DATA_DIR and SOURCE),reason='Real benchmark and source paths not set')
def test_all_target_embeddings_match_source():
    t=load_benchmark(DATA_DIR,split='train')
    v=load_benchmark(DATA_DIR,split='validation')
    for b in (t,v):
        found,missing,e=extract_response_embeddings(Path(SOURCE),b.target_ids)
        assert not missing
        assert found==b.target_ids
        assert np.max(np.abs(e-b.target_embeddings.astype('float32')))==0
