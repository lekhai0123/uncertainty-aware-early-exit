import numpy as np


def risk_coverage(conf, correct):
    order = np.argsort(-conf)
    correct = correct[order]

    risks = []
    coverages = []

    for k in range(1, len(correct) + 1):
        coverages.append(k / len(correct))
        risks.append(1 - correct[:k].mean())

    return np.array(coverages), np.array(risks)


def aurc(cov, risk):
    return np.trapezoid(risk, cov)