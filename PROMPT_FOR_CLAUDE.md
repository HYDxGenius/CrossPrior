# Prompt for a Claude Code session on the training machine

Copy everything below the line into Claude Code on the new machine.

---

You are running a fixed set of training jobs for two papers. Do not change any method, hyper-parameter, split or seed.
The goal is to reproduce the planned result tables exactly as specified. Reply to me in Chinese; keep files, logs and
code comments in English.

**Repositories (code is identical; the PLUS manifest is a superset)**
- https://github.com/HYDxGenius/WitnessMatch: conference version, run groups P1–P3 (122 runs).
- https://github.com/HYDxGenius/WitnessMatch_PLUS: journal version, P1–P3 plus Q1–Q3 (197 runs).

Clone **only WitnessMatch_PLUS** and run everything from it. Its `manifest.tsv` already contains all 122 conference
runs (P groups, priority 1–3) ahead of the journal runs (Q groups, priority 4–6). Never run the same run name twice in
two clones.

**Steps (details in REPRODUCE.md of the repo)**
1. Inspect the machine and tell me the result before starting anything long:
   - GPUs (`nvidia-smi`), CPU cores, RAM, free disk (need about 40 GB for data and weights, plus about 1.4 GB per
     finished run if model_best.pth is kept);
   - CUDA driver version;
   - whether a job scheduler (Slurm etc.) must be used instead of running directly.
   If it is a shared cluster, follow its rules. Never cancel or disturb other users' jobs.
2. Create a Python 3.11 environment. Install torch/torchvision for the local CUDA (prefer torch 2.10.0 /
   torchvision 0.25.0, otherwise any torch ≥ 2.6), then `pip install -r requirements_repro.txt`. Do not change the
   pinned versions of timm (0.4.12), open_clip_torch (3.2.0) or transformers (5.2.0).
3. `bash tools/get_weights.sh`. It must print `weights OK`, and both sha256 lines must say OK. If a checksum fails,
   stop and tell me; do not substitute other weights.
4. `bash tools/download_datasets.sh`, then `python tools/verify_data.py` until it prints `ALL OK`.
   - Semi-Aves comes from the Kaggle competition `semi-inat-2020`. Ask me for Kaggle credentials (I will place
     `~/.kaggle/kaggle.json` myself). Never print, log or commit any token or key.
   - If Semi-Aves unpacks with a different directory nesting, move the directories to match
     `data_index/semiaves/*.txt`. Never edit the index files: they define the splits.
   - Stanford Cars is regenerated from the Hugging Face mirror `tanganke/stanford_cars`. `verify_data.py` checks that
     the regenerated list equals `data_index/cars/*.txt` line by line. If it does not, stop and tell me.
5. wandb: if I give you access (`wandb login` in my own terminal), runs log online. Set `WANDB_ENTITY`
   to the entity I give you. Otherwise the queue logs offline automatically. Never
   ask me to paste an API key into the chat.
6. Train with `python tools/run_queue.py`, in the background (nohup / tmux / sbatch). The queue runs the manifest in
   priority order: P1, P2, P3, then Q1, Q2, Q3.
   - It picks the runs per GPU from GPU memory. You may raise `--per-gpu` if GPU memory and CPU cores allow:
     about 3–4 cores per run, and each run peaks well under 24 GB.
   - If CPU is the bottleneck, lower `--nw` rather than oversubscribing.
   - Use the maximum compute that the machine's rules allow.
   - Restarting is safe: finished runs are skipped and interrupted ones resume.
7. Monitor every 20–30 minutes. Report each finished run in one line: run name and validation acc_last / acc_best.
   - On a crash, read `logs/<run>.out` and fix environment or setup problems only: missing packages, paths, out of
     memory (lower `--per-gpu`), data layout. Never change configs, code logic, seeds or splits to "fix" a result.
     If a real code bug appears, stop that group and tell me with the traceback.
   - A finished run must show `SEALED_TEST written` and `FINAL_METRICS` in its log.
8. After each group, run `python tools/collect.py`. Show me `results_val.tsv` for that group: mean ± std over seeds
   for P1 / Q1, single values elsewhere. Mention any run that differs from `ref_val_last` by more than 3 points.

**Hard rules**
- Validation only:
  - Each run writes `code/saved_models/cub_ssl_bench/<run>/SEALED_test.json`. Never open, cat, parse or print these
     files, and never use test numbers for anything.
  - `collect.py` packs them unopened into `results_bundle.tgz`, which I take back.
- Never tune anything. Baselines run their official USB settings, already in the configs.
- Never fabricate or estimate a number. Report only what is in the logs.
- Do not delete `model_best.pth` unless disk runs out. If it does, ask me first, then use `--drop-best` for later
  runs. `latest_model.pth` is deleted automatically once a run is finished.
- Do not push anything to the GitHub repositories. Do not commit data, weights, logs or results.

**Expected scale**
- 197 runs of 20,480 iterations each:
  - about 2.5 h per run on an A10 (1 per GPU);
  - about 1.6 h per run on an H200 with 2 per GPU;
  - in total about 160 H200 GPU-hours, or about 500 A10 GPU-hours.
- Conference groups P1–P3 come first. Tell me when P1–P3 are complete, and package `results_bundle.tgz` at that
  point.
