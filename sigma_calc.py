import numpy as np

def compute_sigma(Ab):
    Ab = Ab[:800]   # ignore sliver (optional)
    return np.std(Ab / np.mean(Ab))