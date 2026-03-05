import pandas as pd


def print_result_table(final_results):

    rows = []

    for name, stats in final_results.items():

        rows.append({
            "Method": name,
            "AURC mean": round(stats["aurc_mean"],4),
            "AURC std": round(stats["aurc_std"],4)
        })

    df = pd.DataFrame(rows)

    print("\n===== AURC COMPARISON TABLE =====")
    print(df.to_string(index=False))

    return df