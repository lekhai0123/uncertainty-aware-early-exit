import pandas as pd


def compute_accuracy_table(all_results, baseline_full, baseline_early):

    rows = []

    rows.append({
        "Method": "Full baseline",
        "Accuracy": baseline_full[0],
        "Compute": baseline_full[1],
        "Exit rate": 0.0
    })

    rows.append({
        "Method": "Always early exit",
        "Accuracy": baseline_early[0],
        "Compute": baseline_early[1],
        "Exit rate": 1.0
    })

    for name, runs in all_results.items():

        curve = runs[0]["tau_curve"]

        best = max(curve, key=lambda x: x["accuracy"])

        rows.append({
            "Method": name,
            "Accuracy": best["accuracy"],
            "Compute": best["compute"],
            "Exit rate": best["exit_rate"]
        })

    df = pd.DataFrame(rows)

    print("\n===== COMPUTE–ACCURACY TABLE =====")
    print(df.to_string(index=False))

    return df