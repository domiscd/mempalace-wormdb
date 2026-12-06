"""Run bench.py for several backends and sizes, a few times each, and compare.

    python bench_all.py --out DIR [--summary FILE] [--sizes 20000,100000]
                        [--runs 3] [--backends wormwire,rust_exact,chroma] [--native DIR]

One run at a time, each in its own process, so nothing competes for the disk
or the cores. Every run's result is kept in DIR, and a run that is already
there is not repeated: an interrupted comparison picks up where it stopped.
The median of each figure across runs goes to FILE and, as a table, to stdout.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# (figure, label, True when larger is better)
ROWS = [
    ("ingest_docs_per_s", "ingest, docs/s (batches of 1000)", True),
    ("recall_at_10", "recall@10 against exact", True),
    ("query_k10_ms", "vector query k=10", False),
    ("query_k10_p95_ms", "vector query k=10, p95", False),
    ("query_k75_ms", "vector query k=75", False),
    ("query_k500_ms", "vector query k=500", False),
    ("query_k10_wing_ms", "vector query, wing filter", False),
    ("query_k10_wing_room_ms", "vector query, wing+room filter", False),
    ("query_k10_range_ms", "vector query, range filter", False),
    ("query_after_one_write_ms", "vector query right after a write", False),
    ("query_30_in_one_call_ms", "30 queries in one call", False),
    ("query_k10_qps_4_threads", "queries/s, 4 threads", True),
    ("lexical_search_k10_ms", "lexical search k=10", False),
    ("lexical_search_k10_wing_ms", "lexical search, wing filter", False),
    ("get_recent_15_ms", "get_recent(15)", False),
    ("get_recent_1000_ids_only_ms", "get_recent(1000), ids only", False),
    ("get_one_id_ms", "get one id", False),
    ("get_ids50_ms", "get 50 ids", False),
    ("get_where_limit50_ms", "get where wing, limit 50", False),
    ("count_ms", "count", False),
    ("get_all_metadata_ms", "get_all_metadata", False),
    ("contains_doc_limit10_ms", "document $contains, limit 10", False),
    ("single_upsert_ms", "single upsert", False),
    ("single_upsert_p95_ms", "single upsert, p95", False),
    ("single_upserts_per_s_4_threads", "single upserts/s, 4 threads", True),
    ("update_metadata_ms", "update one metadata", False),
    ("update_metadata_1000_in_one_call_ms", "update 1000 in one call", False),
    ("delete_one_ms", "delete one", False),
    ("reopen_ms", "restart: open", False),
    ("reopen_to_first_query_ms", "restart: open to first query answered", False),
    ("reopen_first_lexical_search_ms", "restart: first lexical search", False),
    ("reopen_get_recent_15_ms", "restart: first get_recent(15)", False),
    ("reopen_client_rss_mb", "restart: client memory, MB", False),
    ("reopen_server_rss_mb", "restart: server memory, MB", False),
    ("reopen_server_private_mb", "restart: server memory committed, MB", False),
    ("disk_mb", "disk, MB", False),
]


def run_once(kind, n, path, native):
    done = subprocess.run(
        [sys.executable, os.path.join(HERE, "bench.py"), kind, str(n), "--json", path]
        + (["--native", native] if native else []),
        capture_output=True,
        text=True,
    )
    if done.returncode != 0 or not os.path.exists(path):
        raise SystemExit(f"{kind} {n} failed:\n{done.stderr[-2000:]}")


def summarise(runs):
    """Median of every numeric figure, and how far the runs were apart."""
    middle, spread = {}, {}
    # A figure a later version of bench.py added is in some runs only.
    for key in dict.fromkeys(key for run in runs for key in run):
        values = [run[key] for run in runs if key in run]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            mid = statistics.median(values)
            middle[key] = round(mid, 3)
            if mid and len(values) > 1:
                spread[key] = round((max(values) - min(values)) / abs(mid), 2)
        else:
            middle[key] = values[0]
    failed = {}
    for run in runs:
        failed.update(run.get("errors", {}))
    if failed:
        middle["errors"] = failed
    middle["spread"] = spread
    return middle


def show(value):
    if value is None:
        return "-"
    if isinstance(value, float) and value < 100:
        return f"{value:.3g}"
    return f"{value:,.0f}" if isinstance(value, (int, float)) else str(value)


def table(n, kinds, results):
    lines = [
        f"\n### {n:,} drawers\n",
        "| | " + " | ".join(kinds) + " |",
        "|---|" + "---|" * len(kinds),
    ]
    for key, label, larger in ROWS:
        values = [results[kind].get(key) for kind in kinds]
        numbers = [v for v in values if isinstance(v, (int, float))]
        if not numbers:
            continue
        best = max(numbers) if larger else min(numbers)
        cells = [f"**{show(v)}**" if v == best and len(numbers) > 1 else show(v) for v in values]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True, help="directory for the per-run results")
    parser.add_argument("--summary", help="write the medians to this file")
    parser.add_argument("--sizes", default="20000,100000")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--native", help="directory holding mempalace_core_rs (rust_exact)")
    parser.add_argument(
        "--backends", default="wormwire,rust_exact,sqlite_exact,chroma,wormwire_nosync"
    )
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    kinds = args.backends.split(",")
    summary = {"runs_per_figure": args.runs, "sizes": {}}

    for n in [int(size) for size in args.sizes.split(",")]:
        results = {}
        # Interleaved, so a slow spell on the machine does not land on one backend.
        for turn in range(args.runs):
            for kind in kinds:
                path = os.path.join(args.out, f"{kind}_{n}_{turn}.json")
                if not os.path.exists(path):
                    print(f"running {kind} {n} #{turn + 1}", file=sys.stderr, flush=True)
                    run_once(kind, n, path, args.native)
        for kind in kinds:
            runs = []
            for turn in range(args.runs):
                with open(
                    os.path.join(args.out, f"{kind}_{n}_{turn}.json"), encoding="utf-8"
                ) as fh:
                    runs.append(json.load(fh))
            results[kind] = summarise(runs)
        summary["sizes"][str(n)] = results
        print(table(n, kinds, results), flush=True)

    if args.summary:
        with open(args.summary, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(summary, fh, indent=1)
            fh.write("\n")


if __name__ == "__main__":
    main()
