import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# (A) Single Risk–Coverage curve (low-level)
# =========================================================
def plot_risk_coverage(cov, risk, label=None, max_points=200):

    cov = np.array(cov)
    risk = np.array(risk)

    if len(cov) > max_points:
        idx = np.linspace(0, len(cov)-1, max_points).astype(int)
        cov = cov[idx]
        risk = risk[idx]

    plt.plot(cov, risk, linewidth=2, label=label)

# =========================================================
# (B) Multi Risk–Coverage curves (paper-level)
# =========================================================
def plot_risk_coverage_multi(curves, title=None, save_path=None, max_points=200):

    plt.figure(figsize=(6,5))

    for name,(cov,risk) in curves.items():

        cov = np.array(cov)
        risk = np.array(risk)

        if len(cov) > max_points:
            idx = np.linspace(0,len(cov)-1,max_points).astype(int)
            cov = cov[idx]
            risk = risk[idx]

        plt.plot(cov,risk,linewidth=2,label=name)

    plt.xlabel("Coverage")
    plt.ylabel("Risk")

    if title:
        plt.title(title)

    plt.legend()
    plt.grid(True)

    if save_path:
        plt.savefig(save_path,bbox_inches="tight")

    plt.show()


# =========================================================
# (C) Compute–Accuracy curve
# =========================================================
def plot_compute_accuracy(compute, accuracy, label=None):
    plt.plot(compute, accuracy, marker="o", label=label)
    plt.xlabel("Average Compute")
    plt.ylabel("Accuracy")
    plt.grid(True)


def finalize_compute_accuracy(title=None):
    if title:
        plt.title(title)
    plt.legend()
    plt.show()


# =========================================================
# (D) Exit distribution
# =========================================================
def plot_exit_distribution(exit_mask, title=None):
    early_frac = exit_mask.mean()
    full_frac = 1.0 - early_frac

    plt.figure(figsize=(5, 4))
    plt.bar(["Early exit", "Full exit"], [early_frac, full_frac])
    plt.ylabel("Fraction of samples")

    if title:
        plt.title(title)

    plt.grid(axis="y")
    plt.show()

def plot_aurc_bar(aurc_dict, title=None, save_path=None):
    """
    aurc_dict: dict[name] = aurc_mean
    """
    plt.figure(figsize=(6, 4))

    names = list(aurc_dict.keys())
    values = [aurc_dict[n] for n in names]

    plt.bar(names, values)
    plt.ylabel("AURC ↓")

    if title:
        plt.title(title)

    plt.grid(axis="y")

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()