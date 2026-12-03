import sys
import json
import os
from pathlib import Path
import subprocess

import anndata as ad
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from perturbseq_models import (CONDITIONS, EmbeddingPCA, LinearResponseModel, RidgeFamily,
                               prepare_pseudobulk, replicate_weights, stratified_regression_metrics)


def test_shared_models_ignore_stimulation_and_full_rank_matches_direct():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(120, 5))
    conditions = np.tile(CONDITIONS, 40)
    y = x @ rng.normal(size=(5, 9)) + rng.normal(size=9)
    family = RidgeFamily(x, y, conditions, np.ones(len(x)), False)
    direct, low_rank = list(family.fit_candidates(0.1, [5]))
    np.testing.assert_allclose(direct.predict(x, conditions), low_rank.predict(x, conditions), atol=1e-10)
    np.testing.assert_allclose(direct.predict(x, conditions), direct.predict(x, np.repeat("Rest", len(x))))
    np.testing.assert_allclose(low_rank.predict(x, conditions), low_rank.predict(x, np.repeat("Stim48hr", len(x))))


def test_condition_low_rank_recovers_shared_decoder_model_and_roundtrips(tmp_path):
    rng = np.random.default_rng(29)
    x = rng.normal(size=(240, 5))
    conditions = np.tile(CONDITIONS, 80)
    decoder = rng.normal(size=(11, 2))
    encoders = rng.normal(size=(3, 5, 2))
    intercepts = rng.normal(size=(3, 11))
    y = np.empty((len(x), 11))
    for index, condition in enumerate(CONDITIONS):
        mask = conditions == condition
        y[mask] = x[mask] @ encoders[index] @ decoder.T + intercepts[index]
    family = RidgeFamily(x, y, conditions, np.ones(len(x)), True)
    direct, model = list(family.fit_candidates(1e-10, [2]))
    np.testing.assert_allclose(model.predict(x, conditions), y, atol=1e-7)
    np.testing.assert_allclose(direct.predict(x, conditions), y, atol=1e-7)
    assert model.decoder.shape == (11, 2)
    assert model.encoders.shape == (3, 5, 2)
    assert np.linalg.matrix_rank(model.coefficients.reshape(15, 11), tol=1e-8) == 2
    model.save(tmp_path / "model.npz")
    restored = LinearResponseModel.load(tmp_path / "model.npz")
    np.testing.assert_allclose(restored.predict(x, conditions), model.predict(x, conditions))


def test_reduced_rank_solution_minimizes_the_joint_ridge_objective():
    rng = np.random.default_rng(41)
    x = rng.normal(size=(150, 6))
    x[:, 0] *= 100
    x[:, 1] *= 0.01
    y = rng.normal(size=(150, 12))
    conditions = np.tile(CONDITIONS, 50)
    weights = rng.uniform(0.1, 2, size=len(x))
    family = RidgeFamily(x, y, conditions, weights, False)
    direct, model = list(family.fit_candidates(0.3, [2]))
    # Truncating raw fitted Y (rather than the ridge-whitened cross-product) is
    # a different, generally suboptimal estimator. Check the actual objective.
    _, _, vt = np.linalg.svd(direct.predict(x, conditions) - direct.intercepts[0], full_matrices=False)
    alternative_coef = direct.coefficients[0] @ vt[:2].T @ vt[:2]
    alternative_intercept = family.y_means[0] - family.x_means[0] @ alternative_coef

    def objective(coef, intercept):
        residual = x @ coef + intercept - y
        return np.sum(weights[:, None] * residual ** 2) / weights.sum() + model.effective_penalty * np.sum(coef ** 2)

    assert objective(model.coefficients[0], model.intercepts[0]) <= objective(alternative_coef, alternative_intercept) + 1e-10


def test_pca_does_not_use_validation_or_test_embeddings():
    rng = np.random.default_rng(67)
    a = ad.AnnData(rng.normal(size=(14, 8)), obs=pd.DataFrame(
        {"split": ["train"] * 10 + ["validation"] * 2 + ["test"] * 2},
        index=[f"gene{i}" for i in range(14)],
    ))
    fitted = EmbeddingPCA.fit(a, 4)
    a.X[10:] = 1e9
    changed = EmbeddingPCA.fit(a, 4)
    np.testing.assert_allclose(fitted.mean, changed.mean)
    np.testing.assert_allclose(fitted.components, changed.components)
    assert set(fitted.train_target_ids) == set(a.obs_names[:10])


def test_donor_weights_prevent_more_guides_from_overweighting_a_donor():
    obs = pd.DataFrame({"target_contrast": ["target"] * 3, "culture_condition": ["Rest"] * 3,
                        "donor_id": ["d1", "d1", "d2"], "n_cells": [10, 30, 5]})
    np.testing.assert_allclose(replicate_weights(obs), [0.125, 0.375, 0.5])


def test_control_matching_uses_full_library_totals_and_preserves_replicates(tmp_path):
    obs = pd.DataFrame({
        "10xrun_id": ["run"] * 4, "donor_id": ["d1", "d1", "d2", "d2"],
        "culture_condition": ["Rest"] * 4, "perturbed_gene_id": ["ntc", "target", "ntc", "target"],
        "benchmark_split": ["control", "train", "control", "train"],
        "is_non_targeting_control": [True, False, True, False], "n_cells": [10, 10, 10, 10],
        "total_counts": [1000.0, 2000.0, 1000.0, 2000.0], "guide_id": ["ntc1", "g1", "ntc2", "g2"],
    }, index=["c1", "r1", "c2", "r2"])
    a = ad.AnnData(X=np.array([[10., 20.], [40., 20.], [30., 10.], [20., 40.]]), obs=obs)
    a.write_h5ad(tmp_path / "counts.h5ad")
    embeddings = ad.AnnData(X=np.ones((1, 4)), obs=pd.DataFrame(
        {"target_contrast": ["target"], "split": ["train"]}, index=["target"],
    ))
    result = prepare_pseudobulk(tmp_path / "counts.h5ad", embeddings)
    expected = np.log2(np.array([[20000., 10000.], [10000., 20000.]]) + 1) - np.log2(
        np.array([[10000., 20000.], [30000., 10000.]]) + 1)
    np.testing.assert_allclose(result.X, expected)
    assert list(result.obs_names) == ["r1", "r2"]
    assert list(result.obs["donor_id"]) == ["d1", "d2"]
    np.testing.assert_allclose(result.obs["replicate_weight"], [0.5, 0.5])
    # Applying the training loader to a held-out file must fail before fitting.
    a.obs["benchmark_split"] = a.obs["benchmark_split"].astype(object)
    a.obs.loc["r1", "benchmark_split"] = "test"
    a.write_h5ad(tmp_path / "test_counts.h5ad")
    with pytest.raises(ValueError, match="Unexpected non-control splits"):
        prepare_pseudobulk(tmp_path / "test_counts.h5ad", embeddings)


def test_training_pipeline_writes_complete_models_without_opening_test_responses(tmp_path):
    rng = np.random.default_rng(93)
    data = tmp_path / "data"
    data.mkdir()
    ids = [f"ENSG{i:011d}" for i in range(7)]
    splits = ["train"] * 4 + ["validation"] * 2 + ["test"]
    metadata = pd.DataFrame({"target_contrast": ids, "split": splits}, index=ids)
    embeddings = ad.AnnData(X=rng.normal(size=(7, 5)), obs=metadata)
    embeddings.write_h5ad(data / "gene_embeddings.h5ad")
    metadata.to_csv(data / "splits.csv", index=False)
    rows, counts = [], []
    for donor in ["d1", "d2"]:
        for condition in CONDITIONS:
            for target, split in [("ntc", "control")] + list(zip(ids[:6], splits[:6])):
                rows.append({"10xrun_id": "run", "donor_id": donor, "culture_condition": condition,
                             "perturbed_gene_id": target, "benchmark_split": split,
                             "is_non_targeting_control": target == "ntc", "n_cells": 10.0,
                             "total_counts": 20000.0, "guide_id": f"{target}_guide"})
                counts.append(rng.poisson(50, size=6).astype(float))
    observations = pd.DataFrame(rows, index=[f"obs{i}" for i in range(len(rows))])
    pseudobulk = ad.AnnData(X=np.stack(counts), obs=observations)
    pseudobulk.write_h5ad(data / "GWCD4i.pseudobulk_benchmark_subset.h5ad")
    (data / "GWCD4i.pseudobulk_test_heldout.h5ad").write_text("Do not open during training")
    output = tmp_path / "run"
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(root / "scripts/train_perturbseq_models.py"),
         "--data-dir", str(data), "--output-dir", str(output), "--pca-components", "2",
         "--ranks", "1", "2", "--ridge-strengths", "0.1", "1"],
        capture_output=True, text=True, env=os.environ | {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    manifest = json.loads((output / "run_manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert not manifest["heldout_test_responses_opened"]
    assert manifest["target_counts"] == {"train": 4, "validation": 2}
    assert len(list((output / "models").glob("*.npz"))) == 4
    predictions = ad.read_h5ad(output / "validation_profile_predictions.h5ad")
    assert predictions.shape == (6, 6)
    assert set(predictions.layers) == {"A", "B", "C", "D"}
    target_metrics = pd.read_csv(output / "validation_target_metrics.csv")
    assert len(target_metrics) == 4 * 2
    assert set(target_metrics["target_contrast"]) == set(ids[4:6])


def test_stratified_metrics_use_weights_and_keep_empty_cluster_bin_groups():
    observations = pd.DataFrame({
        "target_contrast": ["t1", "t1", "t2", "t2"],
        "culture_condition": ["Rest", "Stim8hr", "Rest", "Stim8hr"],
        "leiden_cluster": pd.Categorical(["0", "0", "1", "1"], categories=["0", "1", "2"]),
        "go_bp_slim_term_count_bin": ["GOSLIM_Q1", "GOSLIM_Q1", "GOSLIM_Q2", "GOSLIM_Q2"],
        "n_replicates": [2, 3, 4, 5],
    })
    truth = np.array([[1., 2.], [1., 4.], [3., 1.], [2., 3.]])
    prediction = truth + np.array([[1.], [2.], [3.], [4.]])
    domains = {"leiden_cluster": ["0", "1", "2"], "go_bp_slim_term_count_bin": ["GOSLIM_Q1", "GOSLIM_Q2"]}
    table = stratified_regression_metrics(truth, prediction, observations, list(domains),
                                          np.array([1., 3., 1., 1.]), domains)
    assert len(table) == 6
    populated = table[table["n_targets"].gt(0)]
    np.testing.assert_allclose(populated["mse"], [(1 + 3 * 4) / 4, (9 + 16) / 2])
    assert populated["n_targets"].tolist() == [1, 1]
    assert populated["n_replicates"].tolist() == [5, 9]
    assert table.loc[table["n_targets"].eq(0), "rmse"].isna().all()
    assert table.loc[table["n_targets"].eq(0), "n_observations"].eq(0).all()


def test_stratification_rejects_labels_that_change_within_a_target():
    observations = pd.DataFrame({"target_contrast": ["t", "t"], "leiden_cluster": ["0", "1"]})
    with pytest.raises(ValueError, match="changes within a perturbation target"):
        stratified_regression_metrics(np.ones((2, 3)), np.zeros((2, 3)), observations, ["leiden_cluster"])
