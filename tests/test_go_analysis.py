import numpy as np
import pandas as pd
from evaluation.run_go import go_sets,jaccard,maximum_training_go_similarity


def test_jaccard():
    assert jaccard({'a','b'},{'b','c'})==1/3
    assert jaccard({'a'},{'a'})==1
    assert jaccard({'a'},{'b'})==0


def test_similarity_training_only():
    ann=pd.DataFrame({'target_contrast':['tr1','tr1','tr2','va','va'],'go_id':['A','B','C','A','B']})
    sets=go_sets(ann)
    assert maximum_training_go_similarity('va',['tr1','tr2'],sets)==1
    assert np.isnan(maximum_training_go_similarity('missing',['tr1'],sets))
