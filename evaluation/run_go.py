"""GO-BP novelty vs per-target validation errors; never touches held-out test data."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

MODELS = ('embedding_ridge','film_none','film_scale','film_film')


def go_sets(annotations):
    required={'target_contrast','go_id'}
    if not required.issubset(annotations):
        raise ValueError(f'Missing GO columns: {required-set(annotations)}')
    ann=annotations.dropna(subset=list(required))
    return {str(t):set(g['go_id'].astype(str)) for t,g in ann.groupby('target_contrast')}


def jaccard(a,b):
    return len(a&b)/len(a|b) if a or b else np.nan


def maximum_training_go_similarity(target, training_ids, annotation_sets):
    a=annotation_sets.get(str(target))
    if not a:
        return np.nan
    vals=[jaccard(a,annotation_sets[str(t)]) for t in training_ids if str(t) in annotation_sets and annotation_sets[str(t)]]
    return float(max(vals)) if vals else np.nan


def analyze(panel_dir, comparison_dir, go_csv, out_dir):
    out_dir.mkdir(parents=True,exist_ok=True)
    with np.load(panel_dir/'train_model_inputs.npz',allow_pickle=False) as z:
        train_ids=[str(x) for x in z['perts']]
    with np.load(panel_dir/'validation_model_inputs.npz',allow_pickle=False) as z:
        val_ids=[str(x) for x in z['perts']]
        truth=z['Y']
    if set(train_ids)&set(val_ids):
        raise ValueError('Training and validation targets overlap')
    annotation_sets=go_sets(pd.read_csv(go_csv))
    scores={t:maximum_training_go_similarity(t,train_ids,annotation_sets) for t in val_ids}
    metrics=pd.read_csv(comparison_dir/'per_target_metrics.csv')
    required={'target_id','model','lfc_rmse'}
    if not required.issubset(metrics):
        raise ValueError(f'Missing per-target metric columns: {required-set(metrics)}')
    if metrics.duplicated(['model','target_id']).any():
        raise ValueError('Duplicated model-target results')
    if set(metrics['target_id'].astype(str))!=set(val_ids):
        raise ValueError('Per-target metric IDs disagree with validation split')
    metrics['target_id']=metrics['target_id'].astype(str)
    baseline=metrics.loc[metrics.model=='mean_baseline',['target_id','lfc_rmse']].rename(columns={'lfc_rmse':'mean_baseline_rmse'})
    if len(baseline)!=len(val_ids):
        raise ValueError('Mean baseline must cover all validation targets')
    combined=metrics.merge(baseline,on='target_id',validate='many_to_one')
    combined['go_similarity']=combined.target_id.map(scores)
    combined['rmse_improvement_over_mean']=combined.mean_baseline_rmse-combined.lfc_rmse
    # Response magnitude: RMS LFC across all three conditions, computed on validation truth for descriptive analysis only.
    rms=dict(zip(val_ids,np.sqrt(np.mean(truth**2,axis=(1,2)))))
    combined['response_rms']=combined.target_id.map(rms)
    summaries=[]
    for model,group in combined.groupby('model',sort=True):
        group=group.dropna(subset=['go_similarity','lfc_rmse'])
        for metric in ('lfc_rmse','rmse_improvement_over_mean'):
            if len(group)>2 and group.go_similarity.nunique()>1 and group[metric].nunique()>1:
                r,p=spearmanr(group.go_similarity,group[metric])
            else:
                r,p=np.nan,np.nan
            summaries.append({'model':model,'outcome':metric,'n':len(group),'spearman_rho':r,'p_value':p,'mean_outcome':group[metric].mean()})
    combined.to_csv(out_dir/'go_generalization.csv',index=False)
    pd.DataFrame(summaries).to_csv(out_dir/'go_similarity_correlations.csv',index=False)
    try:
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True)
        for ax,model in zip(axes.flat,MODELS):
            group=combined[(combined.model==model)&combined.go_similarity.notna()]
            ax.scatter(group.go_similarity,group.rmse_improvement_over_mean,alpha=0.8)
            ax.axhline(0,color='gray',lw=1,ls='--')
            ax.set_title(model)
            ax.set_xlabel('Max GO-BP Jaccard similarity to training target')
            ax.set_ylabel('RMSE improvement over mean baseline')
        fig.tight_layout()
        fig.savefig(out_dir/'figure2_go_generalization.png',dpi=180)
        plt.close(fig)
    except ImportError:
        print('matplotlib unavailable; CSV outputs saved, figure skipped')
    (out_dir/'metadata.json').write_text(json.dumps({'training_targets':len(train_ids),'validation_targets':len(val_ids),'annotated_validation_targets':sum(np.isfinite(list(scores.values()))),'metric':'mean baseline RMSE minus model RMSE','similarity':'maximum training-target GO BP term Jaccard','test_accessed':False},indent=2))
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--panel-dir',type=Path,required=True)
    ap.add_argument('--comparison-dir',type=Path,required=True)
    ap.add_argument('--go-csv',type=Path,required=True)
    ap.add_argument('--out-dir',type=Path,required=True)
    args=ap.parse_args()
    analyze(args.panel_dir,args.comparison_dir,args.go_csv,args.out_dir)
