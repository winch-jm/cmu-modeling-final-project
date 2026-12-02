"""Nested perturbation-subset learning curves on the fixed validation set.

Runs independent target-level training and train-only FiLM selection for each
training size and random seed. Never loads the held-out test set.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from evaluation import run_comparison as rc
from evaluation.metrics import evaluate_lfc, evaluate_context_effects


def take_targets(full,indices):
    """Subset only target-indexed arrays; keep response-gene embeddings unchanged."""
    return {k:(v[indices] if k in ('Y','S','Ep','perts') else v) for k,v in full.items()}


def validate_subset(subset,validation):
    for k in ('genes','conds','E'):
        if not np.array_equal(subset[k],validation[k]):
            raise ValueError(f'Misaligned {k}')
    if set(subset['perts']) & set(validation['perts']):
        raise ValueError('Train/validation leakage')
    for d in (subset,validation):
        if (d['Y'].shape[1:]!=validation['Y'].shape[1:] or
            d['S'].shape!=d['Y'].shape or d['Ep'].shape[0]!=len(d['perts'])):
            raise ValueError('Misaligned arrays')
        if not all(np.isfinite(d[k]).all() for k in ('Y','S','Ep','E')) or (d['S']<=0).any():
            raise ValueError('Invalid values')


def choose_film(tr,variant,lambda_grid,steps_grid,seed):
    """Model choice is made using training targets only."""
    trials=[]
    for steps in steps_grid:
        # Existing implementation supports fixed step budget selection.
        _, results=rc.film_train_only_selection(tr,variant,tuple(lambda_grid),steps=int(steps),seed=int(seed))
        for record in results:
            trials.append({k:v for k,v in record.items() if k!='training_loss_trace'})
    chosen=min(trials,key=lambda r:r['inner_wrmse'])
    return chosen,trials


def run(panel_dir,out_dir,sizes=(50,100,150,210),seeds=(42,43,44),variants=('none','scale','film'),lambda_grid=(0,1e-4,1e-2),steps_grid=(200,500)):
    torch.set_num_threads(2)
    full=rc.load_npz(panel_dir/'train_model_inputs.npz')
    validation=rc.load_npz(panel_dir/'validation_model_inputs.npz')
    rc.check_inputs(full,validation)
    sizes=tuple(sorted(set(map(int,sizes))))
    if min(sizes)<5 or max(sizes)>len(full['perts']):
        raise ValueError('Invalid training sizes')
    out_dir.mkdir(parents=True,exist_ok=True)
    rows=[]; choices=[]; memberships=[]
    for seed in seeds:
        perm=np.random.default_rng(seed).permutation(len(full['perts']))
        for size in sizes:
            idx=perm[:size]
            tr=take_targets(full,idx)
            validate_subset(tr,validation)
            memberships.extend({'seed':seed,'train_size':size,'target_id':str(t)} for t in tr['perts'])
            mean=np.broadcast_to(tr['Y'].mean(axis=0),validation['Y'].shape).copy()
            ridge,rd=rc.ridge_train_only(tr,validation,seed=seed)
            preds={'zero_baseline':np.zeros_like(validation['Y']), 'mean_baseline':mean,'embedding_ridge':ridge}
            full_tensor=rc.tensor_data(tr)
            val_tensor=rc.tensor_data(validation)
            for variant in variants:
                choice,trials=choose_film(tr,variant,lambda_grid,steps_grid,seed)
                choices.append({'seed':seed,'train_size':size,'variant':variant,**choice,'ridge_alpha':rd['alpha']})
                model,_=rc.train_film(full_tensor,variant,lam=float(choice['lam']),steps=int(choice['steps']),seed=0)
                with torch.no_grad():
                    predictions=model(val_tensor['E'],val_tensor['Ep'])
                    preds['film_'+variant]=predictions.detach().cpu().numpy()
            for model,yhat in preds.items():
                overall=evaluate_lfc(validation['Y'],yhat,se=validation['S'])
                rows.append({'seed':seed,'train_size':size,'model':model,'contrast':'overall',**overall})
                for contrast,metric in evaluate_context_effects(validation['Y'],yhat,conditions=tuple(validation['conds'])).items():
                    rows.append({'seed':seed,'train_size':size,'model':model,'contrast':contrast,**metric})
            print(f'Finished seed={seed}, train_size={size}',flush=True)
    pd.DataFrame(rows).to_csv(out_dir/'scarcity_metrics.csv',index=False)
    pd.DataFrame(choices).to_csv(out_dir/'scarcity_selections.csv',index=False)
    pd.DataFrame(memberships).to_csv(out_dir/'scarcity_subsets.csv',index=False)
    (out_dir/'metadata.json').write_text(json.dumps({'sizes':sizes,'seeds':seeds,'variants':variants,'lambda_grid':lambda_grid,'steps_grid':steps_grid,'validation_targets':len(validation['perts']),'test_accessed':False,'nested_subsets':True},indent=2))
    try:
        import matplotlib.pyplot as plt
        table=pd.DataFrame(rows)
        for fname,contrasts in [('figure3_learning_curves.png',['overall']),('figure3_context_learning_curves.png',['Stim8hr','Stim48hr'])]:
            fig,axes=plt.subplots(1,len(contrasts),figsize=(6*len(contrasts),4),squeeze=False)
            for ax,contrast in zip(axes[0],contrasts):
                metric='rmse' if contrast=='overall' else 'delta_rmse'
                subset=table[table.contrast==contrast]
                for model,group in subset.groupby('model'):
                    by=group.groupby('train_size')[metric].agg(['mean','std']).sort_index()
                    x=by.index.to_numpy(dtype=float)
                    y=by['mean'].to_numpy(dtype=float)
                    sd=by['std'].fillna(0).to_numpy(dtype=float)
                    ax.plot(x,y,marker='o',label=model)
                    ax.fill_between(x,y-sd,y+sd,alpha=.1)
                ax.set_title(contrast)
                ax.set_xlabel('Training perturbation targets')
                ax.set_ylabel(metric+' (lower is better)')
                ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(out_dir/fname,dpi=180)
            plt.close(fig)
    except ImportError:
        print('matplotlib unavailable; figures skipped')
    return pd.DataFrame(rows)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--panel-dir',type=Path,required=True)
    ap.add_argument('--out-dir',type=Path,required=True)
    ap.add_argument('--sizes',nargs='+',type=int,default=[50,100,150,210])
    ap.add_argument('--seeds',nargs='+',type=int,default=[42,43,44])
    ap.add_argument('--variants',nargs='+',choices=['none','scale','film'],default=['none','scale','film'])
    args=ap.parse_args()
    run(args.panel_dir,args.out_dir,sizes=args.sizes,seeds=args.seeds,variants=args.variants)
