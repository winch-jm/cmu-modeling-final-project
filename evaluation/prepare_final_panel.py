from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from evaluation.data_utils import load_benchmark, _strings


def _fingerprint(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def extract_response_embeddings(source_file: Path, requested_ids: tuple[str, ...]):
    """Return only matched source rows in requested gene order; no substitutions."""
    with h5py.File(source_file, 'r') as f:
        ids = _strings(f['obs']['ensembl_gene_id'][()])
        if len(ids) != len(set(ids)):
            raise ValueError('Source gene IDs are not unique')
        lookup = {gene_id: idx for idx, gene_id in enumerate(ids)}
        matched = tuple(g for g in requested_ids if g in lookup)
        missing = tuple(g for g in requested_ids if g not in lookup)
        if not matched:
            raise ValueError('No response genes found in source embeddings')
        matrix = f['X']
        if not isinstance(matrix, h5py.Group) or not {'data', 'indices', 'indptr'} <= set(matrix.keys()):
            raise ValueError('Unsupported source embedding matrix storage')
        width = int(matrix.attrs['shape'][1])
        rowptr = matrix['indptr'][()]
        out = np.zeros((len(matched), width), dtype=np.float32)
        for i, gene_id in enumerate(matched):
            src_row = lookup[gene_id]
            beg, end = int(rowptr[src_row]), int(rowptr[src_row + 1])
            col = matrix['indices'][beg:end]
            values = matrix['data'][beg:end]
            if len(np.unique(col)) != len(col):
                raise ValueError(f'Duplicate dimension indices in {gene_id}')
            out[i, col] = values
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite response-gene embeddings')
    return matched, missing, out


def prepare_final_panel(data_dir: Path, source_file: Path, out_dir: Path):
    train = load_benchmark(data_dir, split='train')
    val = load_benchmark(data_dir, split='validation')
    if train.gene_ids != val.gene_ids or train.conditions != val.conditions:
        raise ValueError('Train/validation panel does not align')
    if set(train.target_ids) & set(val.target_ids):
        raise ValueError('Train/validation targets overlap')
    matched, missing, E = extract_response_embeddings(source_file, train.gene_ids)
    positions = np.array([train.gene_ids.index(g) for g in matched], dtype=int)
    if E.shape[1] != train.target_embeddings.shape[1]:
        raise ValueError('Response and target embedding dimensions differ')
    for split, data in [('train',train),('validation',val)]:
        if not np.isfinite(data.target_embeddings).all():
            raise ValueError('Nonfinite target embeddings')
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_dir / f'{split}_model_inputs.npz',
            Y=data.y[:,:,positions].astype(np.float32),
            S=data.se[:,:,positions].astype(np.float32),
            E=E,
            Ep=data.target_embeddings.astype(np.float32),
            perts=np.array(data.target_ids),
            conds=np.array(data.conditions),
            genes=np.array(matched))
    gene_table = pd.read_csv(data_dir / 'response_genes.csv',dtype={'gene_id':str}).sort_values('response_gene_order')
    gene_table['has_scgenept_embedding'] = gene_table['gene_id'].isin(matched)
    gene_table.to_csv(out_dir / 'gene_coverage.csv',index=False)
    (out_dir / 'included_gene_ids.txt').write_text('\n'.join(matched)+'\n',encoding='utf-8')
    (out_dir / 'excluded_gene_ids.txt').write_text('\n'.join(missing)+'\n',encoding='utf-8')
    meta={'source_embedding_filename':source_file.name,
          'source_embedding_sha256':_fingerprint(source_file),
          'response_gene_count_original':len(train.gene_ids),
          'response_gene_count_included':len(matched),
          'response_gene_count_excluded':len(missing),
          'embedding_dimensions':E.shape[1],
          'train_targets':len(train.target_ids),
          'validation_targets':len(val.target_ids),
          'conditions':list(train.conditions),
          'split_policy':'Use train to fit and tune; validation for assessment; test LFC never opened',
          'source':'Jeff benchmark plus scGenePT GO BP exact Ensembl ID matching; no imputation'}
    (out_dir/'panel_manifest.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    return meta


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--source-embeddings',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(prepare_final_panel(args.data_dir,args.source_embeddings,args.out_dir),indent=2))

if __name__=='__main__':
    main()
