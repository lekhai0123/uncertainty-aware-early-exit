import numpy as np
from scipy.special import softmax


def entropy(logits):
    p = softmax(logits, axis=1)
    return -np.sum(p * np.log(p + 1e-12), axis=1)