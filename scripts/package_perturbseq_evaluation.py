#!/usr/bin/env python3
"""Package existing benchmark outputs for portable CPU-only evaluation."""

import argparse
import gzip
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile


ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ('anndata', 'numpy', 'pandas', 'scipy', 'scikit-learn', 'matplotlib', 'seaborn', 'h5py')
RUN_FILES = (
    'models/A.npz', 'models/B.npz', 'models/C.npz', 'models/D.npz',
    'embedding_pca.npz', 'selected_models.json', 'assignments.csv',
    'complete.json', 'metrics.csv', 'per_target_metrics.csv',
    'stratified_metrics.csv', 'test_embedding_novelty.csv',
    'evaluation_predictions.h5ad', 'hyperparameter_search.csv',
)


def sha256_file(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


VERIFY_SCRIPT = '''#!/usr/bin/env python3
"""Verify extracted bundle contents using only Python's standard library."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
manifest = json.loads((root / 'evaluation_bundle/MANIFEST.json').read_text())
for record in manifest['files']:
    path = root / record['path']
    if not path.is_file() or path.stat().st_size != record['bytes']:
        raise SystemExit(f"Missing file or wrong size: {record['path']}")
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    if h.hexdigest() != record['sha256']:
        raise SystemExit(f"Checksum mismatch: {record['path']}")
print(f"Verified {len(manifest['files'])} files for {manifest['n_runs']} experiments / {manifest['n_models']} model checkpoints.")
'''


def quickstart(results_path, n_targets, n_runs, python_version):
    return f'''# Laptop evaluation bundle: {n_targets:,} perturbation targets

This bundle contains {n_runs} completed experiments and {4 * n_runs} selected Models A–D.
It supports CPU-only evaluation of saved models and generation of figures/CSVs.
No Slurm, GPU, model training, or original DE/pseudobulk source files are required.
Observed outcomes are the existing donor-balanced target-condition LFC profiles.

## Extract and verify

Run from the root of a fresh repo clone, or an empty working folder:

```bash
tar -xzf /path/to/perturbseq_evaluation_1000.tar.gz
python3 evaluation_bundle/verify.py
```

All data files are hashed in `evaluation_bundle/MANIFEST.json` and
`evaluation_bundle/SHA256SUMS`. The archive itself has a separate `.sha256` file.
Source paths retained inside JSON/H5AD metadata are provenance; the bundle can
be relocated. Keep the saved configuration contents unchanged for validation.

## Install and run (macOS/Linux)

Python 3.10–3.12 is recommended. The recorded environment used Python {python_version}.
The requirements pin the main scientific packages and HDF5 reader to recorded
versions; pip resolves their platform-specific transitive dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r evaluation_bundle/requirements-evaluation.txt

python evaluation_bundle/code/plot_presentation_summary.py \\
  --results {results_path} \\
  --output figures/laptop_evaluation
```

On Windows, extract the tar.gz using an archive tool or `tar`, activate with
`.venv\\Scripts\\Activate.ps1`, and run the evaluation command on one line.

The frozen code under `evaluation_bundle/code/` reproduces the packaged workflow.
In a matching repo checkout, the equivalent command is:

```bash
python scripts/plot_presentation_summary.py \\
  --results {results_path} \\
  --output figures/laptop_evaluation
```

## Outputs and interpretation

`figures/laptop_evaluation/` will contain eight PNG/PDF figure pairs, performance
and paired-improvement CSVs, a validation report, captions, and `SUMMARY.md`.
Evaluation reproduces predictions from saved checkpoints, checks the saved
prediction layers/metrics, verifies shared assignments and nested subsets, and
generates the reports. It does not tune or refit models. Runtime depends on CPU,
BLAS configuration, and disk speed; the command processes all {n_runs} experiments.

RMSE is the square root of weighted squared error pooled over response genes
and target-condition profiles. Targets and their three conditions have equal
weight. Split SD is descriptive variation across overlapping splits, not a
confidence interval or independent biological replication.

## Included

- Fixed response profiles, original gene embeddings, target annotations.
- The full split plan, saved per-run assignments, PCA transforms, model factors,
  selected settings, validation searches, predictions, errors, and manifests.
- Frozen evaluation code and the recorded package versions.
- Reference performance CSV and validation report from the original evaluation.

The bundle omits raw pseudobulk counts, replicate-level LFCs, cluster-only source
paths, and existing figure images; these are unnecessary for this evaluation.
The source response-gene panel was chosen before repeated resplitting, so the
comparison is conditional on that fixed panel. Test targets must remain excluded
from fitting and hyperparameter selection.
'''


def verify_archive(archive, expected):
    """Stream every payload back from the archive; check names, sizes and hashes."""
    observed = set()
    with tarfile.open(archive, 'r|gz') as stream:
        for member in stream:
            if not member.isfile() or member.name not in expected or member.name in observed:
                raise ValueError(f'Unexpected archive member: {member.name}')
            if member.size != expected[member.name]['bytes']:
                raise ValueError(f'Archive size mismatch: {member.name}')
            extracted = stream.extractfile(member)
            h = hashlib.sha256()
            for block in iter(lambda: extracted.read(1024 * 1024), b''):
                h.update(block)
            if h.hexdigest() != expected[member.name]['sha256']:
                raise ValueError(f'Archive checksum mismatch: {member.name}')
            observed.add(member.name)
    if observed != set(expected):
        raise ValueError(f'Missing archive members: {sorted(set(expected) - observed)}')
    print(f'Archive verified: {len(observed)} files, all SHA-256 checks passed.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results/perturbseq_protocols_pca32_1000')
    parser.add_argument('--reference', type=Path, default=ROOT / 'figures/presentation_summary_1000')
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/perturbseq_evaluation_1000.tar.gz')
    args = parser.parse_args()
    results = args.results.resolve()
    result_name = results.relative_to(ROOT).as_posix()
    output = args.output.resolve()
    if output.exists() or output.with_name(output.name + '.partial').exists():
        raise FileExistsError(f'Choose a fresh output path: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    plan = json.loads((results / 'splits/plan.json').read_text())
    config = json.loads((results / 'config.json').read_text())
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    versions = {name: version(name) for name in PACKAGES}
    reference_report = json.loads((args.reference / 'validation_report.json').read_text())
    n_runs = len(plan['partitions'])
    if not reference_report['all_checks_passed'] or reference_report['n_runs'] != n_runs:
        raise ValueError('A matching complete validation report is required before packaging.')
    payload = {}

    def include(source, destination):
        source = Path(source)
        if not source.is_file() or source.is_symlink() or destination in payload:
            raise ValueError(f'Missing, duplicate or symlinked payload: {source}')
        payload[destination] = source

    for relative in ('config.json', 'splits/plan.json', 'pool/gene_embeddings.h5ad',
                     'pool/target_condition_lfc.h5ad', 'pool/targets.csv'):
        include(results / relative, f'{result_name}/{relative}')
    config_hash = sha256_file(results / 'config.json')
    for partition in plan['partitions']:
        folder = results / 'runs' / partition['run_id']
        manifest = json.loads((folder / 'complete.json').read_text())
        if manifest['partition'] != partition or manifest['pool_config_sha256'] != config_hash:
            raise ValueError(f'Inconsistent run manifest: {partition["run_id"]}')
        for relative in RUN_FILES:
            include(folder / relative, f'{result_name}/runs/{partition["run_id"]}/{relative}')
    with tempfile.TemporaryDirectory(prefix='perturbseq-evaluation-') as directory:
        staging = Path(directory)
        for filename in ('plot_presentation_summary.py', 'perturbseq_models.py'):
            include(ROOT / 'scripts' / filename, f'evaluation_bundle/code/{filename}')
        for filename in ('validation_report.json', 'performance_and_improvements_summary.csv'):
            include(args.reference / filename, f'evaluation_bundle/reference/{filename}')

        def generated(name, text):
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            include(path, f'evaluation_bundle/{name}')

        generated('README.md', quickstart(result_name, config['n_targets'], n_runs, sys.version.split()[0]))
        generated('requirements-evaluation.txt', ''.join(f'{name}=={value}\n' for name, value in versions.items()))
        generated('verify.py', VERIFY_SCRIPT)
        records = []
        for destination, source in sorted(payload.items()):
            records.append(dict(path=destination, bytes=source.stat().st_size, sha256=sha256_file(source)))
        manifest = dict(format_version=1, source_git_commit=commit, source_results=result_name,
                        n_targets=config['n_targets'], n_runs=n_runs, n_models=4 * n_runs,
                        python_version=sys.version.split()[0], package_versions=versions,
                        compressed_source_files_included=False, no_training_required=True,
                        files=records)
        generated('MANIFEST.json', json.dumps(manifest, indent=2) + '\n')
        generated('SHA256SUMS', ''.join(f'{r["sha256"]}  {r["path"]}\n' for r in records))
        expected = {name: dict(bytes=source.stat().st_size, sha256=sha256_file(source)) for name, source in payload.items()}
        total_bytes = sum(record['bytes'] for record in expected.values())
        print(f'Packing {len(payload)} files ({total_bytes / 1e9:.2f} GB uncompressed), {n_runs} experiments / {4 * n_runs} checkpoints.', flush=True)
        temporary = output.with_name(output.name + '.partial')
        # Payload H5AD/NPZ files are already compressed; level 1 avoids wasting CPU.
        with temporary.open('wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', compresslevel=1, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode='w|', format=tarfile.PAX_FORMAT) as archive:
                for index, (destination, source) in enumerate(sorted(payload.items()), 1):
                    member = archive.gettarinfo(str(source), arcname=destination)
                    member.uid, member.gid, member.uname, member.gname = 0, 0, '', ''
                    member.mtime, member.mode = 0, 0o644
                    member.pax_headers = {}
                    with source.open('rb') as handle:
                        archive.addfile(member, handle)
                    if index % 100 == 0:
                        print(f'Packed {index}/{len(payload)} files', flush=True)
        verify_archive(temporary, expected)
        temporary.replace(output)
        archive_hash = sha256_file(output)
        checksum = output.with_name(output.name + '.sha256')
        checksum.write_text(f'{archive_hash}  {output.name}\n')
        # Sidecar docs make the instructions and contents inspectable before download.
        output.with_name(output.name.removesuffix('.tar.gz') + '.README.md').write_text((staging / 'README.md').read_text())
        output.with_name(output.name.removesuffix('.tar.gz') + '.manifest.json').write_text(json.dumps(
            manifest | dict(archive_bytes=output.stat().st_size, archive_sha256=archive_hash,
                            archive_member_count=len(payload), archive_validation='all member hashes verified'), indent=2) + '\n')
        print(f'Saved {output} ({output.stat().st_size / 1e6:.1f} MB)', flush=True)
        print(f'SHA-256: {archive_hash}', flush=True)


if __name__ == '__main__':
    main()
