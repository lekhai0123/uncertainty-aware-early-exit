import numpy as np


def early_exit_decision(conf, tau, mode="greater"):
    
    if mode == "greater":
        return conf > tau
        
    elif mode == "less":
        return conf < tau