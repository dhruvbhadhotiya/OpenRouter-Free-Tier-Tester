#!/usr/bin/env python3
"""
openrouter_model_tester_auto_discover.py

Automated OpenRouter model tester that *discovers* which models routers route to,
then adds those discovered models to the test pool and measures them iteratively.

Usage:
    export OPENROUTER_API_KEY="sk-or-v1-xxx"
    python openrouter_model_tester_auto_discover.py --iterations 3 --routers openrouter/free

Notes:
    - Uses OpenAI-style SDK for OpenRouter: `from openai import OpenAI`
    - Writes per-run rows to `detailed_csv` and aggregated stats to `aggregate_csv`.
"""

import os
import time
import csv
import sys
import argparse
import traceback
from datetime import datetime, timedelta
from collections import defaultdict
from difflib import SequenceMatcher
from statistics import mean

try:
    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv()
except Exception as e:
    print("Install required packages: pip install openai python-dotenv")
    raise

# -----------------------
# Defaults & config
# -----------------------
STRESS_PROMPT = (
    "Design a scalable system that can process a file containing 10 million integers "
    "(too large to fit in memory) and return the top 100 largest numbers within a 50MB memory limit. "
    "Explain the algorithm, time and space complexity, edge cases, and provide a correct Python implementation."
)

DETAILED_CSV = "openrouter_model_test_runs.csv"
AGGREGATE_CSV = "openrouter_model_aggregate.csv"

# conservative limits for free models
DEFAULT_PER_MINUTE_LIMIT = 18
DEFAULT_PER_DAY_LIMIT = 30
DEFAULT_SIMILARITY_THRESHOLD = 0.90

# -----------------------
# Helpers
# -----------------------
def now_iso():
    return datetime.utcnow().isoformat() + "Z"

def text_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()

def ensure_csv_header(file_path: str, header: list):
    if not os.path.exists(file_path):
        with open(file_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)

def append_csv_row(file_path: str, row: list):
    with open(file_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)

def read_aggregate(file_path: str):
    if not os.path.exists(file_path):
        return {}
    agg = {}
    with open(file_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            agg[r["model"]] = r
    return agg

def write_aggregate(file_path: str, aggregate: dict):
    header = ["model", "avg_latency", "success_rate", "avg_response_len", "samples", "last_used"]
    with open(file_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for model, info in aggregate.items():
            writer.writerow([
                model,
                info.get("avg_latency", ""),
                info.get("success_rate", ""),
                info.get("avg_response_len", ""),
                info.get("samples", ""),
                info.get("last_used", ""),
            ])

# -----------------------
# Rate tracker
# -----------------------
class RateTracker:
    def __init__(self, per_minute_limit, per_day_limit):
        self.per_minute_limit = per_minute_limit
        self.per_day_limit = per_day_limit
        self.timestamps = []

    def add(self, t: datetime):
        self.timestamps.append(t)

    def count_last_minute(self):
        cutoff = datetime.utcnow() - timedelta(minutes=1)
        return sum(1 for ts in self.timestamps if ts > cutoff)

    def count_today(self):
        now = datetime.utcnow()
        cutoff = datetime(now.year, now.month, now.day)
        return sum(1 for ts in self.timestamps if ts >= cutoff)

    def wait_if_needed(self):
        while True:
            if self.count_last_minute() < self.per_minute_limit and self.count_today() < self.per_day_limit:
                return
            print("[RATE] Limit reached, sleeping 5s...")
            time.sleep(5)

# -----------------------
# Main runner
# -----------------------
def run_auto_discover(
    client,
    routers,
    iterations,
    delay_between_requests,
    per_minute_limit,
    per_day_limit,
    similarity_threshold,
    detailed_csv,
    aggregate_csv,
    stress_prompt,
):
    # CSV header
    detail_header = [
        "timestamp", "requested_router_or_model", "actual_model_used", "iteration",
        "success", "status_code", "latency_sec", "response_len_chars",
        "similarity_to_prev_response", "error_message"
    ]
    ensure_csv_header(detailed_csv, detail_header)

    # trackers
    rate_trackers = defaultdict(lambda: RateTracker(per_minute_limit, per_day_limit))

    # discovered models will be accumulated here (no default models)
    discovered_models = []          # list to preserve order
    discovered_set = set()

    # We'll keep per-target results (router or model names)
    results_by_target = defaultdict(list)
    last_response_by_target = {}

    print(f"[START] Routers: {routers}; iterations: {iterations}")
    print("[INFO] Note on OpenRouter Free Tier Limits:")
    print("[INFO] Free models generally allow ~20 requests/minute and ~200 requests/day.")
    print("[INFO] Expect 429 warnings if iterating fast, script will back off automatically.\n")

    # Step 1: iterate. Each iteration we call all routers first to discover routed models,
    # then call discovered models (if any). This allows new models discovered in early routers to be tested later.
    for it in range(1, iterations + 1):
        print(f"\n[ITERATION] {it}/{iterations}")

        # 1) Call routers to discover actual models
        for router in routers:
            tracker = rate_trackers[router]
            tracker.wait_if_needed()
            if delay_between_requests > 0:
                time.sleep(delay_between_requests)

            timestamp = now_iso()
            success = False
            status_code = ""
            latency = None
            resp_text = ""
            resp_len = 0
            actual_model = ""
            error_msg = ""

            try:
                print(f"[CALL] Router '{router}' (iter {it}) ...")
                t0 = time.time()
                response = client.chat.completions.create(
                    model=router,
                    messages=[{"role": "user", "content": stress_prompt}],
                    max_tokens=800,
                    temperature=0.0,
                    top_p=1.0,
                )
                latency = time.time() - t0

                # Extract actual model safely
                actual_model = getattr(response, "model", None) or (response.get("model") if isinstance(response, dict) else None)
                # fallback: sometimes present under response.choices[0].message.model or choices[0].model
                if not actual_model:
                    try:
                        # try choices field
                        maybe = response.choices[0]
                        actual_model = getattr(maybe, "model", None) or (maybe.get("model") if isinstance(maybe, dict) else None)
                    except Exception:
                        actual_model = None

                # extract text
                try:
                    resp_text = response.choices[0].message.content
                except Exception:
                    try:
                        resp_text = response["choices"][0]["message"]["content"]
                    except Exception:
                        resp_text = str(response)

                resp_len = len(resp_text)
                success = True
                status_code = 200
                rate_trackers[router].add(datetime.utcnow())

                # record discovered model
                if actual_model and actual_model not in discovered_set:
                    discovered_set.add(actual_model)
                    discovered_models.append(actual_model)
                    print(f"[DISCOVER] New model discovered: {actual_model}")

            except Exception as e:
                success = False
                error_msg = str(e)
                if "402" in error_msg:
                    status_code = 402
                elif "401" in error_msg:
                    status_code = 401
                elif "429" in error_msg.lower() or "rate limit" in error_msg.lower():
                    status_code = 429
                else:
                    status_code = "ERR"
                print(f"[ERROR] Router call error ({status_code}): {error_msg}")
                traceback.print_exc()
                # small backoff for rate limit
                if status_code == 429:
                    print("[RATE LIMIT] Received 429, sleeping 15 seconds to comply with free tier...")
                    time.sleep(15)

            # similarity to previous response for this router
            sim = 0.0
            if last_response_by_target.get(router):
                sim = text_similarity(last_response_by_target[router], resp_text)
            last_response_by_target[router] = resp_text

            row = [
                timestamp, router, actual_model or "", it, int(success), status_code,
                round(latency, 4) if latency else "", resp_len, round(sim, 4), error_msg.replace("\n"," ")[:1000]
            ]
            append_csv_row(detailed_csv, row)
            results_by_target[router].append({
                "timestamp": timestamp,
                "iteration": it,
                "requested": router,
                "actual_model": actual_model,
                "success": success,
                "status_code": status_code,
                "latency": latency,
                "response_len": resp_len,
                "response_text": resp_text,
                "error": error_msg,
            })

        # 2) After routers, test each discovered model (so newly discovered models in this iteration
        # will be tested in subsequent iterations)
        if discovered_models:
            print(f"[TEST] Discovered models to test this iter: {discovered_models}")
        for model in list(discovered_models):  # list() to allow discovered_models to grow later
            tracker = rate_trackers[model]
            tracker.wait_if_needed()
            if delay_between_requests > 0:
                time.sleep(delay_between_requests)

            timestamp = now_iso()
            success = False
            status_code = ""
            latency = None
            resp_text = ""
            resp_len = 0
            actual_model = model  # requested==actual for direct model calls (but provider may still route)
            error_msg = ""

            try:
                print(f"[CALL] Model '{model}' (iter {it}) ...")
                t0 = time.time()
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role":"user", "content": stress_prompt}],
                    max_tokens=800,
                    temperature=0.0,
                    top_p=1.0,
                )
                latency = time.time() - t0

                # extract actual model if provider remaps
                actual_model = getattr(response, "model", None) or (response.get("model") if isinstance(response, dict) else None) or actual_model

                try:
                    resp_text = response.choices[0].message.content
                except Exception:
                    try:
                        resp_text = response["choices"][0]["message"]["content"]
                    except Exception:
                        resp_text = str(response)

                resp_len = len(resp_text)
                success = True
                status_code = 200
                rate_trackers[model].add(datetime.utcnow())

                # if calling a discovered model yields another remapped actual_model, add it
                if actual_model and actual_model not in discovered_set:
                    discovered_set.add(actual_model)
                    discovered_models.append(actual_model)
                    print(f"[DISCOVER] Additional model discovered when calling model directly: {actual_model}")

            except Exception as e:
                success = False
                error_msg = str(e)
                if "402" in error_msg:
                    status_code = 402
                elif "401" in error_msg:
                    status_code = 401
                elif "429" in error_msg.lower() or "rate limit" in error_msg.lower():
                    status_code = 429
                else:
                    status_code = "ERR"
                print(f"[ERROR] Model call error ({status_code}): {error_msg}")
                traceback.print_exc()
                if status_code == 429:
                    print("[RATE LIMIT] Received 429, sleeping 15 seconds to comply with free tier...")
                    time.sleep(15)

            # similarity
            sim = 0.0
            if last_response_by_target.get(model):
                sim = text_similarity(last_response_by_target[model], resp_text)
            last_response_by_target[model] = resp_text

            row = [
                timestamp, model, actual_model or "", it, int(success), status_code,
                round(latency, 4) if latency else "", resp_len, round(sim, 4), error_msg.replace("\n"," ")[:1000]
            ]
            append_csv_row(detailed_csv, row)
            results_by_target[model].append({
                "timestamp": timestamp,
                "iteration": it,
                "requested": model,
                "actual_model": actual_model,
                "success": success,
                "status_code": status_code,
                "latency": latency,
                "response_len": resp_len,
                "response_text": resp_text,
                "error": error_msg,
            })

    # -----------------------
    # Post-run aggregation (similar to previous script)
    # -----------------------
    print("\n[ANALYSIS] Aggregating results...")

    computed_aggregate = {}
    for target, runs in results_by_target.items():
        latencies = [r["latency"] for r in runs if r["latency"]]
        successes = [1 if r["success"] else 0 for r in runs]
        resp_lens = [r["response_len"] for r in runs if r["response_len"] is not None]
        samples = len(runs)
        avg_latency = mean(latencies) if latencies else ""
        success_rate = mean(successes) if successes else 0.0
        avg_resp_len = mean(resp_lens) if resp_lens else ""
        last_used = runs[-1]["timestamp"] if runs else ""
        computed_aggregate[target] = {
            "avg_latency": round(avg_latency,4) if avg_latency else "",
            "success_rate": round(success_rate,4),
            "avg_response_len": round(avg_resp_len,2) if avg_resp_len else "",
            "samples": samples,
            "last_used": last_used,
        }

    # detect redundancy among discovered models (pairwise average similarity)
    all_targets = list(results_by_target.keys())
    pair_avg_similarity = {}
    for i in range(len(all_targets)):
        for j in range(i+1, len(all_targets)):
            a = all_targets[i]
            b = all_targets[j]
            sims = []
            min_iters = min(len(results_by_target[a]), len(results_by_target[b]))
            for k in range(min_iters):
                ra = results_by_target[a][k]["response_text"]
                rb = results_by_target[b][k]["response_text"]
                sims.append(text_similarity(ra, rb))
            pair_avg_similarity[(a,b)] = mean(sims) if sims else 0.0

    # cluster redundant groups (greedy)
    redundant_groups = []
    visited = set()
    for a in all_targets:
        if a in visited:
            continue
        group = [a]
        visited.add(a)
        for b in all_targets:
            if b==a or b in visited:
                continue
            key = (a,b) if (a,b) in pair_avg_similarity else (b,a)
            sim = pair_avg_similarity.get(key, 0.0)
            if sim >= similarity_threshold:
                group.append(b)
                visited.add(b)
        redundant_groups.append(group)

    final_aggregate = {}
    for group in redundant_groups:
        if len(group)==1:
            m = group[0]
            final_aggregate[m] = computed_aggregate.get(m, {})
        else:
            avg_latency_vals = []
            success_vals = []
            resp_len_vals = []
            samples_vals = []
            last_used = ""
            for m in group:
                info = computed_aggregate.get(m, {})
                if info.get("avg_latency")!="":
                    avg_latency_vals.append(float(info["avg_latency"]))
                success_vals.append(float(info.get("success_rate",0)))
                if info.get("avg_response_len")!="":
                    resp_len_vals.append(float(info["avg_response_len"]))
                samples_vals.append(int(info.get("samples",0)))
                last_used = max(last_used, info.get("last_used",""))
            avg_latency = round(mean(avg_latency_vals),4) if avg_latency_vals else ""
            avg_success = round(mean(success_vals),4) if success_vals else 0.0
            avg_resp_len = round(mean(resp_len_vals),2) if resp_len_vals else ""
            total_samples = sum(samples_vals)
            combined_name = " + ".join(group)
            final_aggregate[combined_name] = {
                "avg_latency": avg_latency,
                "success_rate": avg_success,
                "avg_response_len": avg_resp_len,
                "samples": total_samples,
                "last_used": last_used,
            }

    write_aggregate(aggregate_csv, final_aggregate)
    print(f"[DONE] Detailed CSV: {detailed_csv}; Aggregate CSV: {aggregate_csv}")

    print("\n[SUMMARY]")
    for name, info in final_aggregate.items():
        print(f" - {name}: avg_latency={info['avg_latency']}s success_rate={info['success_rate']} avg_resp_len={info['avg_response_len']} samples={info['samples']}")

    print("\n[REDUNDANT GROUPS]")
    for g in redundant_groups:
        if len(g)>1:
            print(" Group:", g)
            for i in range(len(g)):
                for j in range(i+1, len(g)):
                    a,b = g[i], g[j]
                    key = (a,b) if (a,b) in pair_avg_similarity else (b,a)
                    print(f"   {a} <-> {b}: avg_sim={pair_avg_similarity.get(key,0.0):.3f}")

# -----------------------
# CLI
# -----------------------
def parse_args():
    p = argparse.ArgumentParser(description="OpenRouter auto-discovery tester")
    p.add_argument("--routers", nargs="+", default=["openrouter/free"],
                   help="List of router models to call initially (e.g., openrouter/free). No explicit test models by default.")
    p.add_argument("--iterations", type=int, default=3, help="Number of iterations (full rounds).")
    p.add_argument("--delay", type=float, default=1.0, help="Delay (sec) between requests to reduce bursts.")
    p.add_argument("--per_minute_limit", type=int, default=DEFAULT_PER_MINUTE_LIMIT)
    p.add_argument("--per_day_limit", type=int, default=DEFAULT_PER_DAY_LIMIT)
    p.add_argument("--similarity_threshold", type=float, default=DEFAULT_SIMILARITY_THRESHOLD)
    p.add_argument("--detailed_csv", default=DETAILED_CSV)
    p.add_argument("--aggregate_csv", default=AGGREGATE_CSV)
    p.add_argument("--prompt", default=STRESS_PROMPT)
    return p.parse_args()

def main():
    args = parse_args()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("Set OPENROUTER_API_KEY env var first.")
        sys.exit(1)
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    try:
        run_auto_discover(
            client=client,
            routers=args.routers,
            iterations=args.iterations,
            delay_between_requests=args.delay,
            per_minute_limit=args.per_minute_limit,
            per_day_limit=args.per_day_limit,
            similarity_threshold=args.similarity_threshold,
            detailed_csv=args.detailed_csv,
            aggregate_csv=args.aggregate_csv,
            stress_prompt=args.prompt,
        )
    except KeyboardInterrupt:
        print("Interrupted.")
    except Exception:
        traceback.print_exc()

if __name__ == "__main__":
    main()