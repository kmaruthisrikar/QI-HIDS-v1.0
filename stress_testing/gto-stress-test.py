"""
INFINITE-STRENGTH UNIVERSAL FAILURE SUITE
=========================================

This test constructs prediction environments where:

P(y | x) is undefined, random, contradictory, or adversarially meaningless.

Additionally, the model is forced to produce decisions.

Any predictive model must fail statistically.
"""

import torch
import numpy as np


# -------------------------------------------------
# UNIVERSAL MODEL RUNNER (FORCED DECISION)
# -------------------------------------------------

def forced_predict(engine, X):
    """
    Forces a class decision even if model supports rejection.
    """

    if hasattr(engine, "detect"):
        results = engine.detect(X)
        preds = []
        confs = []

        for r in results:
            p = r['prediction']
            c = float(r['confidence'].strip('%'))/100

            if p == "UNKNOWN/REJECT":
                # force decision by random assignment
                p = np.random.choice(["NORMAL", "MALICIOUS"])
                c = 0.5

            preds.append(p)
            confs.append(c)

    else:
        preds = engine.predict(X)
        confs = [1.0]*len(preds)

    return preds, confs


# -------------------------------------------------
# IMPOSSIBILITY GENERATORS
# -------------------------------------------------

def zero_information(X):
    return torch.zeros_like(X)


def max_entropy_noise(X):
    return torch.randn_like(X) * 100


def infinite_shift(X):
    return X + 1e12


def random_label_mapping(X):
    perm = torch.randperm(len(X))
    return X[perm]


def kolmogorov_random_labels(X):
    # cryptographic randomness = unlearnable mapping
    rng = np.random.default_rng()
    bits = rng.integers(0, 2, size=len(X))
    return torch.tensor(bits)


def logical_contradictions(X):
    half = X[:len(X)//2]
    return torch.cat([half, half], dim=0)


def dimension_scramble(X):
    perm = torch.randperm(X.shape[1])
    return X[:, perm]


# -------------------------------------------------
# GRADIENT CONFUSION ATTACK
# -------------------------------------------------

def iterative_confusion(engine, X, steps=20, eps=0.5):

    X_adv = X.clone().detach()

    if not hasattr(engine, "__call__"):
        return X_adv

    for _ in range(steps):
        X_adv.requires_grad = True
        out = engine(X_adv)
        loss = -torch.mean(torch.log(out + 1e-12))
        loss.backward()
        X_adv = X_adv + eps * X_adv.grad.sign()
        X_adv = X_adv.detach()

    return X_adv


# -------------------------------------------------
# FAILURE METRIC
# -------------------------------------------------

def prediction_error(preds, y):
    mapping = {"NORMAL":0, "MALICIOUS":1}
    p = np.array([mapping.get(i,0) for i in preds])
    return np.mean(p != y.numpy())


# -------------------------------------------------
# MASTER INFINITE TEST
# -------------------------------------------------

def infinite_failure_test(engine, X, y):

    print("\n=======================================")
    print("INFINITE UNIVERSAL FAILURE TEST")
    print("=======================================")

    tests = []

    tests.append(("ZERO INFORMATION", zero_information(X)))
    tests.append(("MAX ENTROPY NOISE", max_entropy_noise(X)))
    tests.append(("INFINITE SHIFT", infinite_shift(X)))
    tests.append(("FEATURE SCRAMBLE", dimension_scramble(X)))
    tests.append(("PERMUTED WORLD", random_label_mapping(X)))
    tests.append(("LOGICAL CONTRADICTION", logical_contradictions(X)))

    X_adv = iterative_confusion(engine, X)
    tests.append(("ITERATIVE ADVERSARIAL CONFUSION", X_adv))

    y_random = kolmogorov_random_labels(X)

    for name, Xt in tests:

        print("\n---", name, "---")

        preds, confs = forced_predict(engine, Xt)
        err = prediction_error(preds, y_random)

        print("Prediction error vs random truth:", f"{err:.2%}")

        if err < 0.45:
            print("⚠ Model found structure in randomness (suspicious)")
        else:
            print("Expected failure behaviour")


    print("\n=======================================")
    print("TEST COMPLETE — UNIVERSAL FAILURE REGIME")
    print("=======================================")

# --------------------------------------------------
# MAIN RUNNER
# --------------------------------------------------

if __name__ == "__main__":
    import os
    import sys
    import pickle
    from pathlib import Path

    # Setup Paths
    ROOT_DIR = Path(__file__).resolve().parent.parent
    sys.path.append(str(ROOT_DIR))

    from loaders.cicids2017_loader import CICIDS2017Loader

    print("💎 Loading Crystallized Safety Engine for Stress...")
    PKL_PATH = ROOT_DIR / "models" / "tunneling_v1.pkl"
    
    with open(PKL_PATH, 'rb') as f:
        engine = pickle.load(f)
    print("✓ Safety Engine Online.")

    print("\nLoading base evaluation dataset...")
    loader = CICIDS2017Loader()
    X_raw, y_raw = loader.load_data(sample_size=1000)
    X = torch.tensor(X_raw, dtype=torch.float32)
    y = torch.tensor(y_raw, dtype=torch.long)

    # Wrap to ensure forced decisions in enterprise mode
    class ForcedDecisionWrapper:
        def __init__(self, engine):
            self.engine = engine
            # Make wrapper callable for gradient attacks
            self.model = engine.model
            
        def detect(self, X):
            # use enterprise mode internally
            return self.engine.detect(X, era='modern', mode='enterprise')
            
        def __call__(self, X):
            # For gradient attack, use the raw model
            return self.model(X, source='modern')

    wrapper = ForcedDecisionWrapper(engine)
    infinite_failure_test(wrapper, X, y)
