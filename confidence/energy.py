import numpy as np
from scipy.special import logsumexp

def energy(logits):

    from scipy.special import logsumexp

    e = -logsumexp(logits, axis=1)

    # normalize 0-1
    e = (e - e.min()) / (e.max() - e.min() + 1e-12)

    return e