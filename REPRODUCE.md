# Reproducing every run

Everything needed to regenerate the experiments is in this repository except the images and the three pre-trained
weights, which the scripts download. The label splits are fixed:

- **Validation:** 5 images per class are held out from the official train split with a fixed `RandomState(0)`. This
  holdout is independent of the run seed.
- **Labelled subset:** sampled from the rest by USB's `split_ssl_data` with the run seed.
- **Unlabelled pool:** everything else in train, with the labelled images included.
- **Semi-Aves:** uses its official `l_train` / `u_train_in` / `val` / `test` lists. `num_labels` is ignored.
- **Image lists:** the exact lists (paths and labels) are shipped in `data_index/`. `tools/verify_data.py` checks that
  the downloaded data matches them file by file.

Model selection uses **validation only**. Each run also evaluates its best-on-val checkpoint once on the official
test set and writes `SEALED_test.json`. Nothing about that file is printed. Do not open it while deciding anything.

## 1. Environment

```bash
conda create -n wm python=3.11 -y && conda activate wm
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128   # match your CUDA
pip install -r requirements_repro.txt
```

## 2. Weights (about 1.6 GB)

```bash
bash tools/get_weights.sh        # -> weights/, sha256-checked, strict-load-checked
```

## 3. Data (about 20–25 GB; Semi-Aves needs a Kaggle account that accepted the `semi-inat-2020` rules)

```bash
bash tools/download_datasets.sh            # -> data/{CUB_200_2011,stanford_cars,fgvc-aircraft-2013b,food-101,semi-aves}
python tools/verify_data.py                # must end with ALL OK
```

Semi-Aves archives sometimes unpack with an extra directory level. If `verify_data.py` reports missing files, move
the directories so that `data/semi-aves/{trainval_images,u_train_in,test}/...` match the paths in
`data_index/semiaves/*.txt`.

## 4. Train

```bash
python tools/run_queue.py --dry                     # list what will run
nohup python tools/run_queue.py > queue.log 2>&1 &  # all groups in priority order, all GPUs
python tools/run_queue.py --groups P1_main_ours     # or a subset
```

- **Concurrency:** `--per-gpu` is chosen from GPU memory: 1 on 24 GB cards, 2 on 80 GB+ cards. Each run needs about
  3–4 CPU cores for data loading (`--nw`).
- **Run length:** one run is 20,480 iterations at batch size 32 + 32. That takes about 2.5 h on an A10 and about 1.6 h
  on an H200 with 2 runs on the GPU.
- **Restarting:** the queue can be restarted at any time. Finished runs (logs/<run>.out has `FINAL_METRICS`) are
  skipped, and interrupted runs resume from `latest_model.pth`.
- **wandb:** used if you are logged in, otherwise offline (`wandb sync` later).

Rows without a file in `configs/` (P6–P8) are not trained by the queue; `run_queue.py` skips them and says so.

```bash
python tools/export_splits.py            # splits/<setting>_s0/{lb,ulb,val,test_SEALED}.txt, identical to the SSL runs
python tools/clip_baselines.py           # clipzs_* and clipLP_* rows
```

## 5. Collect

```bash
python tools/collect.py      # -> results_val.tsv (validation only) + results_bundle.tgz (logs + sealed files)
```

`manifest.tsv` lists every run with its group, priority and, where it already exists, the validation accuracy obtained
by the authors (`ref_val_last`, `ref_val_best`, `ref_site`). On CUB with 1 label per class, seed-to-seed spread is
2–4 points. A difference of more than about 3 points on a fixed seed is worth a look, but it is not necessarily a bug:
cuDNN and data-loader non-determinism remain.

## Run groups

| Group | What | Seeds |
|---|---|---|
| P1_main_ours | WitnessMatch on CUB (200/400/1000 labels), Cars (196/392/980), Aircraft (100/200/500), Food-101 (101/202/505), Semi-Aves (official) | 0, 1, 2 |
| P2_baseline | FreeMatch, SemiVisBooster, FixMatch, FlexMatch, SoftMatch on the same 13 settings; official hyper-parameters, same backbone, schedule and budget | 0 |
| P3_ablation_ICME | CUB 200/400: component chain (A1), learned vs frozen anchor (A2), how the witness is used (A3); CUB 200: fusion weight and refresh period (A4) | 0 |
| P4_supervised | fully-supervised upper bound (all train labels minus the val holdout; Semi-Aves: l_train + u_train_in labels), one per dataset | 0 |
| P5_ablation_ICME_extra | CUB: refresh on student features instead of the frozen witness (A2b, 200/400), no confidence filter (A4, 200); Cars 196: component chain A1 | 0 |
| P6_clip_script | CLIP zero-shot and CLIP linear probe on the 13 settings, `tools/export_splits.py` then `tools/clip_baselines.py` (not in the queue) | 0 |
| P7_port_official | FineSSL, Tip-Adapter-F, CLIP-LoRA, TransCLIP on the 13 settings: ported official code, see PROMPT_ADDENDUM.md (not in the queue) | 0 |
| P8_port_lowprio | DebiasPL- and ZeroMatch-style comparisons, last (not in the queue) | 0 |
| Q1_main_crossprior | CrossPrior Teaching (teacher born in CLIP space, grown as DINOv2 prototypes; `zs_space: dino`) on the same 13 settings | 0, 1, 2 |
| Q2_ablation_IJCV | CUB 200/400 on the CrossPrior config: fusion rule (entropy / reliability weights, agreement gate, teacher only), 3 sub-centres per class, refresh period K = 512 / 2048 / 4096, fusion weight a = 0.3 / 0.7 | 0 |
| Q3_budget_curve | CUB 600 / 800 / 1600 / 2000 labels: CrossPrior, WitnessMatch, SemiVisBooster, FreeMatch | 0 |
| Q4_ablation_IJCV_extra | CUB 200/400 on CrossPrior: never grown (B1), foreign teacher from step 0 with / without language (B2), prior family DINOv2-S/L, CLIP-B/16 image tower, CLIP-L/14, supervised ViT-B, MAE-B (B3; `tools/get_weights.sh --extra`), fixed scale / student-sharpness calibration (B4), all / top-25% / no-labelled prototype evidence (B5), kNN-10 capacity (B7), grow once at 4k then freeze (B8) | 0 |
| Q5_backbone_cls | second backbone: plain CLIP ViT-B/16 with the CLS head (no LAST pooling), CrossPrior / WitnessMatch / FreeMatch / SemiVisBooster on CUB 200 and Cars 196 | 0 |

The P groups are listed first because the journal version uses them too (same baselines; WitnessMatch is the
"same-prior" variant). Not in the manifest: the Semi-Aves out-of-class robustness row (optional) and NABirds (dropped).

The method names in the code: WitnessMatch is `zsmatch3` (file `code/semilearn/algorithms/freematch/zs_match3.py`); CrossPrior is `zsmatch3` with `zs_space: dino`.

### Ablation switches in `zs_match3.py` (defaults = the published method, bit-identical teachers)

`zs_foreign` (dinov2_b, dinov2_s, dinov2_l, clip_b16, clip_l14, vit_b_sup, mae_b), `zs_filter` (median, all, top25),
`zs_lb_in_proto` (1, 0), `zs_calib` (match, fixed, student), `zs_refine_stop` (0 or an iteration), `zs_knn` (0 or k),
`zs_birth` (clip, dino), `zs_refine_space` (clip, student).
