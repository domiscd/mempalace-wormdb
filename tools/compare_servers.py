"""Run bench.py against several server builds in turn and set the medians side by side.

    python tools/compare_servers.py OUT_DIR ROUNDS SIZES NAME=SERVER_EXE[@DIR] [...]
    python tools/compare_servers.py out 7 20000,100000 before=old.exe now=zig-out/bin/mempalace-wormdb.exe

A build that has to be driven by the client of its time names the directory
that holds that bench.py and mempalace_wormwire.py after an @.

Two runs of the benchmark minutes apart differ by more than most changes are
worth: a small read took 0.030 ms one afternoon and 0.041 ms that evening on the
same build. So a figure that moved is only believed when builds are alternated
in one sitting: every round runs each build once, the order rotating, and the
median over the rounds is compared with the first build named.

Old builds are kept by the compiler: .zig-cache/o/*/mempalace-wormdb.exe, by time.
"""

import json
import os
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    if len(sys.argv) < 5:
        raise SystemExit(__doc__)
    out, rounds = os.path.abspath(sys.argv[1]), int(sys.argv[2])
    sizes = [int(size) for size in sys.argv[3].split(",")]
    builds, benches = {}, {}
    for pair in sys.argv[4:]:
        name, _, server = pair.partition("=")
        builds[name], _, bench_dir = server.partition("@")
        benches[name] = os.path.join(os.path.abspath(bench_dir or HERE), "bench.py")
    names = list(builds)
    os.makedirs(out, exist_ok=True)
    runs = {(n, name): [] for n in sizes for name in names}
    for turn in range(rounds):
        order = names[turn % len(names) :] + names[: turn % len(names)]
        for n in sizes:
            for name in order:
                path = os.path.join(out, f"{name}_{n}_{turn}.json")
                done = subprocess.run(
                    [sys.executable, benches[name], "wormwire", str(n), "--json", path],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=dict(os.environ, MEMPALACE_WORMDB_SERVER=os.path.abspath(builds[name])),
                )
                if done.returncode != 0 or not os.path.exists(path):
                    raise SystemExit(f"{name} {n} failed:\n{done.stderr[-2000:]}")
                with open(path, encoding="utf-8") as handle:
                    runs[(n, name)].append(json.load(handle))
        print(f"round {turn + 1} of {rounds} done", flush=True)
    medians = {}
    for n in sizes:
        print(f"== {n} rows: {', '.join(names)} (change against {names[0]})")
        for key, value in runs[(n, names[0])][0].items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or key in ("n", "dim")
            ):
                continue
            mids = [
                statistics.median(run[key] for run in runs[(n, name)] if key in run)
                if any(key in run for run in runs[(n, name)])
                else None
                for name in names
            ]
            medians[f"{n}/{key}"] = dict(zip(names, mids))
            cells = [f"{mids[0]:>11.3f}"]
            for mid in mids[1:]:
                if mid is None:
                    cells.append(f"{'-':>11} {'':8}")
                else:
                    change = (mid - mids[0]) / mids[0] * 100 if mids[0] else 0.0
                    cells.append(f"{mid:>11.3f} ({change:+5.1f}%)")
            print(f"  {key:38s} " + " ".join(cells))
    with open(os.path.join(out, "medians.json"), "w", encoding="utf-8") as handle:
        json.dump(medians, handle, indent=1)


if __name__ == "__main__":
    main()
