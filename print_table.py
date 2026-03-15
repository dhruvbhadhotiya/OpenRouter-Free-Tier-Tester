import pandas as pd
import os
from datetime import datetime
import webbrowser

CSV_PATH = "openrouter_model_test_runs.csv"
OUT_HTML = "model_aggregate.html"


def load_csv():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"{CSV_PATH} not found")

    df = pd.read_csv(CSV_PATH)

    # Clean column names
    df.columns = [c.strip() for c in df.columns]

    # Ensure model column exists
    if "actual_model_used" not in df.columns:
        raise Exception("Column 'actual_model_used' not found in CSV")

    # Convert numeric columns safely
    for col in ["latency_sec", "response_len_chars"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Success column
    if "success" in df.columns:
        df["success"] = pd.to_numeric(df["success"], errors="coerce").fillna(0)

    return df


def aggregate_models(df):

    grouped = df.groupby("actual_model_used")

    rows = []

    for model, g in grouped:

        samples = len(g)

        avg_latency = g["latency_sec"].mean()
        avg_resp_len = g["response_len_chars"].mean()
        success_rate = g["success"].mean()

        failures = (g["success"] == 0).sum()

        last_used = ""
        if "timestamp" in g.columns:
            last_used = g["timestamp"].max()

        rows.append({
            "model": model,
            "samples": samples,
            "success_rate": round(success_rate, 3),
            "avg_latency_sec": round(avg_latency, 3),
            "avg_response_len": round(avg_resp_len, 1),
            "failures": failures,
            "last_used": last_used
        })

    agg_df = pd.DataFrame(rows)

    # Sort best models first
    agg_df = agg_df.sort_values(
        by=["success_rate", "avg_latency_sec"],
        ascending=[False, True]
    )

    return agg_df


def export_html(df):

    html = f"""
    <html>
    <head>
    <meta charset="utf-8">
    <title>OpenRouter Model Leaderboard</title>
    <style>
    body {{font-family: Arial; margin:20px}}
    table {{border-collapse: collapse; width:100%}}
    th, td {{border:1px solid #ddd; padding:8px}}
    th {{background:#f4f4f4}}
    </style>
    </head>
    <body>

    <h2>OpenRouter Model Leaderboard</h2>
    <p>Generated: {datetime.utcnow().isoformat()}Z</p>

    {df.to_html(index=False)}

    </body>
    </html>
    """

    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"HTML saved → {OUT_HTML}")

    try:
        webbrowser.open("file://" + os.path.abspath(OUT_HTML))
    except:
        pass


def main():

    df = load_csv()

    agg = aggregate_models(df)

    print("\nModel Leaderboard:\n")
    print(agg)

    export_html(agg)


if __name__ == "__main__":
    main()