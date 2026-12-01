import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch

from evaluation.metrics import evaluate_lfc, evaluate_context_effects
from evaluation.ridge_adapter import pca_train_only, choose_alpha_nested
from scripts.embedding_ridge import fit as ridge_fit, predict as ridge_predict
from scripts.film_program_model import ProgramModel, loss_fn


def load_npz(file):
    with np.load(file,allow_pickle=False) as z:
        return {key:z[key] for key in z.files}

def check_inputs(tr, va):
    for key in ('genes','conds','E'):
        if not np.array_equal(tr[key],va[key]):
            raise ValueError(f'Misaligned {key}')
    if tr['Y'].shape!=(210,3,1348) or va['Y'].shape!=(45,3,1348):
        raise ValueError('Unexpected benchmark dimensions')
    if set(tr['perts']) & set(va['perts']):
        raise ValueError('Train/validation target overlap')
    for split,d in [('train',tr),('validation',va)]:
        if not np.isfinite(d['Y']).all() or not np.isfinite(d['S']).all() or (d['S']<=0).any():
            raise ValueError(f'Invalid {split} response values')
        if not np.isfinite(d['E']).all() or not np.isfinite(d['Ep']).all():
            raise ValueError('Nonfinite embeddings')

def ridge_train_only(tr,va,seed):
    from evaluation.data_utils import BenchmarkData
    train=BenchmarkData('train',tuple(tr['perts']),tuple(tr['conds']),tuple(tr['genes']),tr['Y'].astype(float),tr['S'].astype(float),tr['Ep'].astype(float))
    grid=(1.,10.,100.,1000.,10000.,100000.,1000000.)
    alpha,scores=choose_alpha_nested(train,list(grid),n_components=32,folds=5,seed=seed)
    Xtr,Xva=pca_train_only(tr['Ep'],va['Ep'],32)
    mu,theta=ridge_fit(Xtr,tr['Y'],alpha)
    return ridge_predict(mu,theta,Xva),{'alpha':alpha,'alpha_grid':grid,'inner_cv_weighted_mse':scores}

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def tensor_data(d):
    a={k:torch.from_numpy(d[k].astype('float32')).to(DEVICE) for k in ('Y','S','E','Ep')}
    a['w']=1/a['S'].clamp(min=0.05).square()
    return a

def train_film(train, variant,lam,steps,seed=0,lr=0.01,k=3):
    torch.manual_seed(seed)
    model=ProgramModel(train['E'].shape[1], k,train['Y'].shape[1],variant=variant).to(DEVICE)
    opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=lr)
    mask=torch.ones(train['Y'].shape[:2],dtype=torch.bool,device=DEVICE)
    history=[]
    for j in range(steps):
        opt.zero_grad()
        loss=loss_fn(model,train,mask,lam)
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        loss.backward()
        if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
            raise ValueError('Nonfinite gradient')
        torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=10)
        opt.step()
        if j in (0,steps//2,steps-1):history.append((j+1,float(loss.detach())))
    return model,history

def wrmse_np(y,yhat,se):
    w=1/np.maximum(se,0.05)**2
    return float(np.sqrt(np.sum(w*(y-yhat)**2)/np.sum(w)))


def film_train_only_selection(tr, variant, lam_grid, steps_grid=(200, 500), seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(tr['perts']))
    n_hold = max(1, round(0.2 * len(idx)))
    fit_idx, hold_idx = idx[n_hold:], idx[:n_hold]

    def subset(indices):
        return tensor_data({
            key: val[indices] if key in ('Y', 'S', 'Ep') else val
            for key, val in tr.items()
            if key in ('Y', 'S', 'E', 'Ep')
        })

    fit = subset(fit_idx)
    held = subset(hold_idx)
    results = []

    for lam in lam_grid:
        for steps in steps_grid:
            model, history = train_film(fit, variant, lam, steps, seed=seed)

            with torch.no_grad():
                pred = model(held['E'], held['Ep']).cpu().numpy()

            score = wrmse_np(
                held['Y'].cpu().numpy(),
                pred,
                held['S'].cpu().numpy()
            )

            results.append({
                'variant': variant,
                'lam': lam,
                'steps': steps,
                'inner_wrmse': score,
                'fit_targets': len(fit_idx),
                'holdout_targets': len(hold_idx),
                'training_loss_trace': history
            })

    best = min(results, key=lambda r: r['inner_wrmse'])
    return best, results


def run(panel_dir,out_dir,seed=42,lam_grid=(0.,1e-4,1e-2)):
    torch.set_num_threads(2)
    tr=load_npz(panel_dir/'train_model_inputs.npz')
    va=load_npz(panel_dir/'validation_model_inputs.npz')
    check_inputs(tr,va)
    out_dir.mkdir(parents=True,exist_ok=True)
    pred_ridge,rd=ridge_train_only(tr,va,seed=seed)
    mean=np.broadcast_to(np.mean(tr['Y'],axis=0),va['Y'].shape).copy()
    preds={'zero_baseline':np.zeros_like(va['Y']),'mean_baseline':mean,'embedding_ridge':pred_ridge}
    records=[]; traces=[]
    full=tensor_data(tr)
    validate=tensor_data(va)
    for variant in ('none','scale','film'):
        best,scores=film_train_only_selection(tr,variant,lam_grid,seed=seed)
        records.extend(scores)
        chosen=best['lam']
        selected_steps=best['steps']
        model,trace=train_film(full,variant,chosen,steps=selected_steps,seed=seed)
        with torch.no_grad():
            preds['film_'+variant]=model(validate['E'],validate['Ep']).detach().cpu().numpy()
            tr_pred=model(full['E'],full['Ep']).detach().cpu().numpy()
        traces.append({'variant':variant,'chosen_lambda':chosen,'chosen_steps':selected_steps,'train_prediction_rms':float(np.sqrt(np.mean(tr_pred**2))),'validation_prediction_rms':float(np.sqrt(np.mean(preds['film_'+variant]**2))),'loss_trace':trace})
        print('Finished',variant,'chosen lambda',chosen,'train RMS',traces[-1]['train_prediction_rms'],flush=True)
    metrics=[]; per_target=[]
    for name,yh in preds.items():
        assert yh.shape == va['Y'].shape
        r=evaluate_lfc(va['Y'],yh,se=va['S'])
        metrics.append({'model':name,'contrast':'overall',**r})
        for contrast,result in evaluate_context_effects(va['Y'],yh,conditions=tuple(va['conds'])).items():
            metrics.append({'model':name,'contrast':contrast,**result})
        for i,t in enumerate(va['perts']):
            rec={'model':name,'target_id':t,'lfc_rmse':float(np.sqrt(np.mean((va['Y'][i]-yh[i])**2)))}
            for c,cond in enumerate(va['conds']):
                if cond=='Rest':continue
                rec[f'delta_rmse_{cond}']=float(np.sqrt(np.mean(((va['Y'][i,c]-va['Y'][i,0])-(yh[i,c]-yh[i,0]))**2)))
            per_target.append(rec)
    pd.DataFrame(metrics).to_csv(out_dir/'validation_metrics.csv',index=False)
    pd.DataFrame(per_target).to_csv(out_dir/'per_target_metrics.csv',index=False)
    np.savez_compressed(out_dir/'validation_predictions.npz',**preds,perts=va['perts'],conds=va['conds'],genes=va['genes'])
    pd.DataFrame([{k:v for k,v in r.items() if k!='training_loss_trace'} for r in records]).to_csv(out_dir/'train_only_selection.csv',index=False)
    (out_dir/'metadata.json').write_text(json.dumps({'ridge':rd,'film':traces,'train_only_selection':records,'steps_grid':[200,500],'seed':seed,'lambda_grid':lam_grid,'gene_panel':1348,'test_accessed':False,'validation_used_for_model_selection':False,'notes':'Exploratory fixed-compute training-only holdout lambda selection; check convergence before claims.'},indent=2))
    print(pd.DataFrame(metrics)[['model','contrast','rmse','weighted_rmse','delta_rmse','pearson_pooled','delta_pearson_pooled']].to_string(index=False),flush=True)
    return metrics

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--panel-dir',type=Path,default=Path('results/evaluation/final_panel'))
    ap.add_argument('--out-dir',type=Path,default=Path('results/evaluation/phase5'))
    ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args()
    run(args.panel_dir,args.out_dir,seed=args.seed)
