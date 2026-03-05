import numpy as np
from scipy.special import softmax


def margin(logits):
    p = softmax(logits, axis=1)
    top2 = np.sort(p, axis=1)[:, -2:]
    return top2[:, 1] - top2[:, 0]   # p_max - p_second