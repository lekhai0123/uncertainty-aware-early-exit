import numpy as np
import torch
import json
from pathlib import Path
import matplotlib.pyplot as plt
from evaluation.tables import print_result_table
from evaluation.compute_table import compute_accuracy_table
from evaluation.flops import compute_exit_flops

# =============================
# Framework imports
# =============================
from datasets.mnist import get_mnist_loaders
from datasets.cifar10 import get_cifar10_loaders
from models.mlp_early_exit import EarlyExitMLP
from models.resnet18_early_exit import EarlyExitResNet18
from training.train import train
from inference.extract_logits import extract_logits
from calibration.temperature import TemperatureScaler
from selective.early_exit import early_exit_decision
from evaluation.metrics import risk_coverage, aurc
from evaluation.plots import (
    plot_risk_coverage,
    plot_risk_coverage_multi,
    plot_compute_accuracy,
    finalize_compute_accuracy,
    plot_aurc_bar,
    plot_exit_distribution
)

from confidence.msp import msp
from confidence.entropy import entropy
from confidence.margin import margin
from confidence.energy import energy


# =============================
# CONFIG
# =============================
SEEDS = [1]
EPOCHS = 10
DEVICE = "cpu"

TAU_LIST = np.linspace(0.1, 0.99, 15)

CONF_METHODS = {
    "MSP": msp,
    "Entropy": entropy,
    "Margin": margin,
    "Energy": energy,
}

RESULT_DIR = Path("results")
RESULT_DIR.mkdir(exist_ok=True)


# =============================
# STORAGE
# =============================
all_results = {}
baseline_stats = []
early_baseline_stats = []   # FIX 1
random_rc_curves = []
fullcov_rc_curves = []


# =============================
# MAIN LOOP
# =============================
for seed in SEEDS:
    torch.manual_seed(seed)
    np.random.seed(seed)

    print(f"\n===== Seed {seed} =====")

    # 1️⃣ Data
    train_loader, val_loader, test_loader = get_cifar10_loaders()

    # 2️⃣ Model
    model = EarlyExitResNet18()

    # 3️⃣ Train
    train(model, train_loader, epochs=EPOCHS, device=DEVICE)
    exit1_flops, exit2_flops = compute_exit_flops(model)
    
    EXIT_COST = {
        "exit1": exit1_flops / exit2_flops,
        "exit2": 1.0
    }
    print("FLOPs:")
    print("exit1:", exit1_flops)
    print("exit2:", exit2_flops)
    print("normalized:", EXIT_COST)

    # 4️⃣ Extract logits
    val_logits, val_labels = extract_logits(model, val_loader, DEVICE)
    test_logits, test_labels = extract_logits(model, test_loader, DEVICE)

    # =============================
    # BASELINE FULL COMPUTE
    # =============================
    baseline_preds = test_logits["exit2"].argmax(1)
    baseline_acc = (baseline_preds == test_labels).mean()
    baseline_compute = EXIT_COST["exit2"]

    print(f"Baseline → Acc={baseline_acc:.4f}, Compute={baseline_compute}")

    baseline_stats.append((baseline_acc, baseline_compute))

    # =============================
    # BASELINE: Always early exit
    # =============================
    early_preds = test_logits["exit1"].argmax(1)
    early_acc = (early_preds == test_labels).mean()
    early_compute = EXIT_COST["exit1"]

    print(
        f"Early Exit Baseline → "
        f"Acc={early_acc:.4f}, Compute={early_compute}"
    )

    # FIX 1: chỉ lưu, không plot
    early_baseline_stats.append((early_acc, early_compute))

    # =============================
    # CALIBRATION (exit1)
    # =============================
    scaler = TemperatureScaler()
    scaler.fit(val_logits["exit1"], val_labels)

    val_logits["exit1"] = scaler.scale(val_logits["exit1"])
    test_logits["exit1"] = scaler.scale(test_logits["exit1"])

    # FIX 2: correct predictor for RC
    exit1_correct = (test_logits["exit1"].argmax(1) == test_labels)

    # =============================
    # SELECTIVE BASELINES
    # =============================

    # (A) Full Coverage baseline
    full_cov = np.array([1.0])
    full_risk = np.array([1.0 - exit1_correct.mean()])
    fullcov_rc_curves.append((full_cov, full_risk))

    print(
        f"Selective Full Coverage → "
        f"Coverage=1.0 | Risk={full_risk[0]:.4f}"
    )

    # (B) Random Selective baseline
    rand_conf = np.random.rand(len(exit1_correct))
    cov_rand, risk_rand = risk_coverage(rand_conf, exit1_correct)
    rand_aurc = aurc(cov_rand, risk_rand)

    random_rc_curves.append((cov_rand, risk_rand))

    print(
        f"Random Selective → "
        f"AURC={rand_aurc:.4f}"
    )

    # =============================
    # CONFIDENCE METHODS
    # =============================
    for name, conf_fn in CONF_METHODS.items():
        if name in ["Entropy", "Energy"]:
            mode = "less"
        else:
            mode = "greater"
        print(f"→ {name}")

        val_conf = conf_fn(val_logits["exit1"])
        test_conf = conf_fn(test_logits["exit1"])

        # ----- Risk–Coverage -----
        if name in ["Entropy", "Energy"]:
            rc_conf = -test_conf
        else:
            rc_conf = test_conf

        cov, risk = risk_coverage(rc_conf, exit1_correct)
        aurc_score = aurc(cov, risk)

        # ----- Sweep τ -----
        tau_curve = []

        for tau in TAU_LIST:

            exit_mask = early_exit_decision(test_conf, tau, mode)

            avg_compute = (
                exit_mask.mean() * EXIT_COST["exit1"]
                + (1 - exit_mask.mean()) * EXIT_COST["exit2"]
            )

            preds = np.zeros_like(test_labels)

            preds[exit_mask] = test_logits["exit1"][exit_mask].argmax(1)
            preds[~exit_mask] = test_logits["exit2"][~exit_mask].argmax(1)

            acc = (preds == test_labels).mean()

            tau_curve.append({
                "tau": float(tau),
                "compute": float(avg_compute),
                "accuracy": float(acc),
                "exit_rate": float(exit_mask.mean())
            })

        print(f"   AURC={aurc_score:.4f}")

        all_results.setdefault(name, []).append({
            "seed": seed,
            "aurc": aurc_score,
            "rc_curve": (cov.tolist(), risk.tolist()),
            "tau_curve": tau_curve
        })

        plot_risk_coverage(cov, risk, label=name)

    plt.title(f"Risk–Coverage (Seed {seed})")
    plt.legend()
    plt.show()


# =============================
# AGGREGATE RESULTS
# =============================
final = {}

baseline_acc_mean = float(np.mean([x[0] for x in baseline_stats]))
baseline_compute_mean = float(np.mean([x[1] for x in baseline_stats]))

early_acc_mean = float(np.mean([x[0] for x in early_baseline_stats]))
early_compute_mean = float(np.mean([x[1] for x in early_baseline_stats]))

for name, runs in all_results.items():

    aurcs = [r["aurc"] for r in runs]

    final[name] = {
        "aurc_mean": float(np.mean(aurcs)),
        "aurc_std": float(np.std(aurcs))
    }


# =============================
# SAVE JSON
# =============================
with open(RESULT_DIR / "cifar10_early_exit.json", "w") as f:
    json.dump({
        "baseline_full": {
            "accuracy": baseline_acc_mean,
            "compute": baseline_compute_mean
        },
        "baseline_early": {
            "accuracy": early_acc_mean,
            "compute": early_compute_mean
        },
        "selective": final
    }, f, indent=2)


print("\n=== FINAL RESULTS ===")
print("Full Baseline:", baseline_acc_mean, baseline_compute_mean)
print("Early Baseline:", early_acc_mean, early_compute_mean)
table = print_result_table(final)
compute_accuracy_table(
    all_results,
    (baseline_acc_mean, baseline_compute_mean),
    (early_acc_mean, early_compute_mean)
)
for k, v in final.items():
    print(k, v)


# ==========================================================
# VISUALIZATION
# ==========================================================

plt.figure(figsize=(6, 4))

for name, runs in all_results.items():

    curve = runs[0]["tau_curve"]

    compute = [p["compute"] for p in curve]
    acc = [p["accuracy"] for p in curve]

    plot_compute_accuracy(compute, acc, label=name)


# Baseline points
plt.scatter(
    baseline_compute_mean,
    baseline_acc_mean,
    marker="x",
    s=120,
    label="Baseline (Full Compute)"
)

plt.scatter(
    early_compute_mean,
    early_acc_mean,
    marker="s",
    s=120,
    label="Baseline (Always Early Exit)"
)

finalize_compute_accuracy(
    title="Compute–Accuracy Trade-off "
)
plot_exit_distribution(exit_mask)

# ==========================================================
# EXIT RATE vs TAU
# ==========================================================
plt.figure(figsize=(6, 4))

for name, runs in all_results.items():
    curve = runs[0]["tau_curve"]

    taus = [p["tau"] for p in curve]
    exit_rates = [p["exit_rate"] for p in curve]

    plt.plot(taus, exit_rates, label=name)

plt.xlabel("Threshold τ")
plt.ylabel("Early-exit Rate")
plt.title("Early Exit Behavior")
plt.legend()
plt.grid(True)
plt.show()


# ==========================================================
# FINAL RISK–COVERAGE
# ==========================================================
rc_curves = {}

for name, runs in all_results.items():
    cov, risk = runs[0]["rc_curve"]
    rc_curves[name] = (np.array(cov), np.array(risk))


rand_cov_mean = np.mean([c for c, _ in random_rc_curves], axis=0)
rand_risk_mean = np.mean([r for _, r in random_rc_curves], axis=0)

rc_curves["Random Selective"] = (rand_cov_mean, rand_risk_mean)
rc_curves["Full Coverage"] = fullcov_rc_curves[0]

plot_risk_coverage_multi(
    rc_curves,
    title="Risk–Coverage Comparison (MNIST)"
)


# ==========================================================
# AURC BAR CHART
# ==========================================================
aurc_means = {
    name: stats["aurc_mean"]
    for name, stats in final.items()
}

plot_aurc_bar(
    aurc_means,
    title="AURC Comparison (MNIST)"
)