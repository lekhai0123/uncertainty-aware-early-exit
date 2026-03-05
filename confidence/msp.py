import numpy as np
from scipy.special import softmax


def msp(logits):
    return softmax(logits, axis=1).max(axis=1)