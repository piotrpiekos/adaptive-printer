---
venue: ICRA
year: 2024
repo: piotrpiekos__adaptive-printer
url: https://github.com/piotrpiekos/adaptive-printer
commit: 08a9efc
paper: Utilizing a Malfunctioning 3D Printer by Modeling Its Dynamics with Machine Learning
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, Dockerfile.dockerignore, docker/run_demo.py, docker/run_upstream.py
base_image: python:3.11-slim
gpu_required: "no"
data: "downloaded: the authors' dataset.zip from the get_data.sh Dropbox link (490 MB, 2.7 GB unpacked, 1000 CSV files); corruption table bundled"
demo: "replays the recorded trajectories through the digital twin, then runs the unmodified src/evaluate.py for all six models and compares their ABRMSE (50 files by default, FILES=0 for all 1000)"
run_command: "docker build -t osrr/piotrpiekos__adaptive-printer:demo . && docker run --rm -e FILES=0 -v $PWD/data/dataset:/dataset:ro osrr/piotrpiekos__adaptive-printer:demo"
result: partial
result_detail: "all 1000 released files: ABRMSE naive 28.55, oracle 0.62, lgb 12.99, independent_lgb 4.06, rf 19.32, independent_rf 4.13; oracle < every learned model < naive as pre-set (PASS); digital twin reproduces 50223002/50223002 recorded axis steps; paper is closed access, so its numbers could not be compared"
fixes: "README command lacks the required --model flag; file list sorted, because upstream's os.listdir order decides which trajectories are drawn; random-forest predictions cached for speed (output files identical on 10 files); libgomp1 added for LightGBM"
image_size: 568 MB
build_minutes: 1
work_minutes: 72
date: "2026-12-22"
---

# adaptive-printer — Utilizing a Malfunctioning 3D Printer (ICRA 2024)

## Summary

A 3D printer axis is corrupted, so that a unit step moves by a wrong, position-dependent amount. The method fits a regression model on one observed trajectory of the corrupted printer and uses it to choose controls that keep the print close to the wanted shape. The models are classical (random forest and LightGBM); there is no neural network.

The authors' evaluation ran on their full released dataset (1000 printer bodies) for all six models. Every learned model reduces the mean error against the non-adaptive printer, by 32 % (rf) to 86 % (independent_lgb). The criterion set beforehand passes. The result is `partial` because the paper is closed access and its table could not be read: the numbers here were **not compared with the paper's**.

## Repository

- `src/evaluate.py`: per file, fits on the longest trajectory, plans up to 3 randomly drawn trajectories, prints them on the simulator, reports the RMSE. ABRMSE is the mean over files.
- `src/models/simple_ml.py`: the six models. `src/Simulator.py`: digital twin, a table of real step sizes (5000 corruptions x 1100 positions).
- `get_data.sh`: dataset download (the link worked on 2026-12-21).

## Steps

1. **Paper.** IEEE Xplore refused the automated PDF request (HTTP 418). Unpaywall lists the paper as closed; arXiv, Semantic Scholar and the second author's page gave no open copy. Neither the README nor the git history contains result numbers. Only the abstract was read.
2. **Pass criterion**, written on 2026-12-22 before the first run and not changed: (A) the digital twin reproduces at least 99.9 % of the recorded axis steps within 1e-6; (B) on the full 1000-file dataset, mean ABRMSE satisfies oracle < each of rf, independent_rf, lgb, independent_lgb < naive.
3. **Image.** `python:3.11-slim` with the pinned `requirements.txt`; built the first time.
4. **Pilot on 10 files.** The demo printed `FAIL`: rf averaged 64.18 against naive 35.68, because of one file (`1750622_1.csv`: rf 510.0, naive 55.5). The criterion was defined on the full set and was kept.
5. **Speed.** `docker/run_upstream.py` caches random-forest predictions. With the cache off, the per-file CSVs of rf, independent_rf and naive on the same 10 files are byte-identical.
6. **Full run** on 1000 files, then the default 50-file demo.
7. **README command.** `python src/evaluate.py naive` stops with `error: the following arguments are required: --model`. The working form is `--model naive`.

## Result

Full dataset, one run (upstream's fixed seed 0):

```
[demo] digital twin reproduces 50223002/50223002 recorded axis steps (100.000 %)
model               ABRMSE    median  vs naive  better than naive
naive              28.5531   19.1435     +0.0%         0/1000
oracle              0.6192    0.5079    -97.8%       998/1000
lgb                12.9878    5.0695    -54.5%       841/1000
independent_lgb     4.0598    0.6122    -85.8%       949/1000
rf                 19.3218    6.6733    -32.3%       775/1000
independent_rf      4.1260    0.5732    -85.5%       934/1000
[demo] twin >= 99.9 %: True; oracle < every learned model < naive: True
[demo] RESULT: PASS
```

All runs, ABRMSE:

| Files | naive | oracle | lgb | independent_lgb | rf | independent_rf | Demo |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 (pilot) | 35.68 | 0.51 | 13.94 | 2.79 | 64.18 | 3.24 | FAIL |
| 50 (default) | 31.02 | 0.53 | 12.48 | 4.09 | 22.95 | 4.42 | PASS |
| 1000 (full) | 28.55 | 0.62 | 12.99 | 4.06 | 19.32 | 4.13 | PASS |
| Paper | not available | | | | | | |

The errors are in the simulator's position units; the repository does not state a physical unit.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/piotrpiekos__adaptive-printer.git
cd piotrpiekos__adaptive-printer
bash get_data.sh          # 490 MB, unpacks to data/dataset (2.7 GB)
docker build -t osrr/piotrpiekos__adaptive-printer:demo .
# 50 files, about 3 minutes; add -e FILES=0 for all 1000 (about 1 hour)
docker run --rm \
    -v "$PWD/data/dataset:/dataset:ro" osrr/piotrpiekos__adaptive-printer:demo
```

## Limitations / notes

- No comparison with the paper's numbers. Someone with IEEE access can compare the table above directly.
- The means hide a heavy tail. The learned models do no better than naive on 51 (independent_lgb) to 225 (rf) of the 1000 files, and rf exceeds an error of 100 on 36 files (naive: 39). The cause was not investigated.
- The test trajectories are drawn from all trajectories of the file, including the longest one used for fitting (`evaluate.py`, `np.random.choice(all_trajectories, ...)`), so some tests are in-sample.
- The forests use NumPy's global random stream, which also draws the test trajectories. rf and independent_rf are therefore tested on different trajectories from the other models, and per-file comparisons with naive are not strictly paired for them.
- The digital twin check shows that data and simulator are consistent with each other; it says nothing about a real printer.
- Only the released `fast = True` planner was run, and only one seed.
- Containers were limited to 3 CPU cores. The host was shared, so times are indicative only.

## Reviewer note (2026-12-22)

- Recomputed from the per-file CSVs of the full run: the six ABRMSE means, the counts of files better than naive and the counts above 100 agree with the text. The repository's `results/` folder is empty, so it holds no reference numbers.
- The result stays `partial`: the authors' evaluation ran in full on their data, but the paper's table was not available for comparison. The pass criterion only checks the ordering of the models.
- The 10-file pilot printed `FAIL` because of one outlier file; the criterion had been defined on the full set beforehand and was not changed.

## Additional checks (2026-12-22)

- With the sorted file list, the trajectory used for fitting is among the test trajectories in 170 of the 1000 files (naive, oracle, lgb, independent_lgb).
- With the file list reversed, 951 of the 1000 files get a different set of test trajectories; the naive ABRMSE is 28.36 instead of 28.55. The other models were not run in this order.
- On 5 files, the draws of oracle, lgb and independent_lgb are the same as those of naive, and those of rf and independent_rf differ on all 5.
