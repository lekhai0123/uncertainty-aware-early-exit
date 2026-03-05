import numpy as np


def tune_threshold(conf, correct, coverages):
    best_tau, best_risk = None, 1e9
    for c in coverages:
        k = int(len(conf) * c)
        idx = np.argsort(-conf)[:k]
        risk = 1 - correct[idx].mean()
        if risk < best_risk:
            best_risk = risk
            best_tau = np.sort(conf)[-k]
    return best_tau