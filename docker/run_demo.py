"""Headless demo: check the digital twin, then run the paper's evaluation.

1. Replays the released trajectories through src/Simulator.py's corruption table.
2. Runs src/evaluate.py for every model on the same printer bodies.
3. Prints the ABRMSE table and one [demo] RESULT line.
"""
import csv
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import loadmat

APP = Path(__file__).resolve().parent.parent
DATASET = Path(os.environ.get("DATASET", "/dataset"))
ALL_MODELS = "naive oracle lgb independent_lgb rf independent_rf"
LEARNED = ("lgb", "independent_lgb", "rf", "independent_rf")


def check_simulator(files):
    """Share of recorded steps that the corruption table reproduces."""
    table = loadmat(APP / "data/simulation/add_dudw_data.mat")["all_data"][:5000]
    good = total = 0
    for path in files:
        rows = np.genfromtxt(path, delimiter=",", ndmin=2)
        for corr, ideal, real, ctrl, real_next in ((1, 4, 5, 6, 8), (2, 9, 10, 11, 13)):
            step = table[rows[:, corr].astype(int) - 1,
                         np.rint(rows[:, ideal]).astype(int) - 1]
            predicted = rows[:, real] + rows[:, ctrl] * step
            good += int((np.abs(predicted - rows[:, real_next]) < 1e-6).sum())
            total += len(rows)
    return good, total


def run_model(model, work, out):
    start = time.time()
    with open(out / f"{model}.log", "w", encoding="utf-8") as log:
        code = subprocess.run([sys.executable, str(APP / "docker/run_upstream.py"), model],
                              cwd=work, stdout=log, stderr=subprocess.STDOUT,
                              check=False).returncode
    print(f"[demo] {model}: exit code {code}, {time.time() - start:.0f} s", flush=True)
    if code != 0:
        return None
    result = work / f"results/{model}_dist_with_names.csv"
    (out / result.name).write_bytes(result.read_bytes())
    with open(result, newline="", encoding="utf-8") as handle:
        return {row["names"]: float(row["errors"]) for row in csv.DictReader(handle)}


def main():
    files = sorted(DATASET.glob("*.csv"))
    if not files:
        sys.exit(f"[demo] no CSV files in {DATASET}: run get_data.sh and mount data/dataset")
    count = int(os.environ.get("FILES", "50"))
    if 0 < count < len(files):
        files = [files[i * len(files) // count] for i in range(count)]
    models = os.environ.get("MODELS", ALL_MODELS).split()

    work = Path(tempfile.mkdtemp(prefix="printer_"))
    out = Path(os.environ.get("OUT_DIR", work / "out"))
    out.mkdir(parents=True, exist_ok=True)
    (work / "results").mkdir()
    (work / "data/dataset").mkdir(parents=True)
    (work / "src").symlink_to(APP / "src")
    (work / "data/simulation").symlink_to(APP / "data/simulation")
    for path in files:
        (work / "data/dataset" / path.name).symlink_to(path)

    print(f"[demo] {len(files)} printer bodies, models: {' '.join(models)}", flush=True)
    good, total = check_simulator(files)
    print(f"[demo] digital twin reproduces {good}/{total} recorded axis steps "
          f"({100 * good / total:.3f} %)", flush=True)

    with ThreadPoolExecutor(int(os.environ.get("JOBS", "3"))) as pool:
        errors = dict(zip(models, pool.map(lambda m: run_model(m, work, out), models)))
    if None in errors.values():
        print("[demo] RESULT: FAIL (a model did not finish)")
        sys.exit(1)

    naive = errors.get("naive")
    print(f"{'model':16s} {'ABRMSE':>9s} {'median':>9s} {'vs naive':>9s} {'better than naive':>18s}")
    mean = {}
    for model, err in errors.items():
        values = np.array(list(err.values()))
        mean[model] = values.mean()
        line = f"{model:16s} {mean[model]:9.4f} {np.median(values):9.4f}"
        if naive:
            wins = sum(err[name] < naive[name] for name in err)
            line += f" {100 * (mean[model] / np.mean(list(naive.values())) - 1):+8.1f}% {wins:9d}/{len(err)}"
        print(line)

    if not {"naive", "oracle"} <= set(mean):
        print("[demo] RESULT: not judged (needs naive and oracle)")
        return
    twin_ok = good / total >= 0.999
    order_ok = all(mean["oracle"] < mean[m] < mean["naive"] for m in LEARNED if m in mean)
    passed = twin_ok and order_ok
    print(f"[demo] twin >= 99.9 %: {twin_ok}; oracle < every learned model < naive: {order_ok}")
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
