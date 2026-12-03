"""Model selection independent of partition generation and test evaluation."""

import numpy as np
import pandas as pd

from perturbseq_models import MODEL_NAMES, RidgeFamily, regression_metrics


def select_models(train_x, train_y, train_conditions, train_weights,
                  validation_x, validation_y, validation_conditions, validation_weights,
                  ridge_strengths, ranks):
    """Fit on training only; select four models using validation MSE only."""
    best, scores, trials = {}, {}, []
    for dependent in (False, True):
        family = RidgeFamily(train_x, train_y, train_conditions, train_weights, dependent)
        for strength in sorted(set(ridge_strengths)):
            for model in family.fit_candidates(strength, sorted(set(ranks))):
                metrics = regression_metrics(validation_y, model.predict(validation_x, validation_conditions),
                                             validation_weights)
                trials.append(dict(model=model.name, description=MODEL_NAMES[model.name],
                                   ridge_strength=model.ridge_strength, response_rank=model.rank,
                                   effective_penalty=model.effective_penalty,
                                   parameter_count=model.parameter_count, validation_rmse=metrics['rmse'],
                                   validation_mse=metrics['mse']))
                score = metrics['mse']
                replace = model.name not in best or score < scores[model.name] - 1e-12
                if not replace and np.isclose(score, scores[model.name], rtol=1e-10, atol=1e-12):
                    replace = model.parameter_count < best[model.name].parameter_count
                if replace:
                    best[model.name], scores[model.name] = model, score
    return best, pd.DataFrame(trials)
