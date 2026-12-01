# Addendum to PROMPT_FOR_CLAUDE.md (round 2)

Copy everything below the line into the same Claude Code session after the first prompt (or together with it).

---

The repository has been updated. Run `git pull` in the WitnessMatch_PLUS clone. Commits made before this do not
change any result: default settings reproduce the earlier teachers bit for bit. Then:

## A. New queue groups (train.py, same rules as before)

The queue now has 248 train.py runs (manifest.tsv also lists 104 script and port rows). In priority order:

| Priority | Group | Notes |
|---|---|---|
| 1 | P1_main_ours | |
| 2 | P2_baseline | |
| 3 | P3_ablation_ICME | |
| 4 | P4_supervised | |
| 5 | P5_ablation_ICME_extra | |
| 8 | Q1_main_crossprior | |
| 9 | Q2_ablation_IJCV | |
| 10 | Q3_budget_curve | |
| 11 | Q4_ablation_IJCV_extra | needs `bash tools/get_weights.sh --extra` (DINOv2-S/L, MAE-B); CLIP-L/14 and the supervised ViT-B are downloaded by open_clip / timm |
| 12 | Q5_backbone_cls | |

Restart `tools/run_queue.py` after the pull. Finished runs are skipped. A running queue does not pick up the new
groups until it is restarted, so restart it only between runs or let the current runs finish first.

## B. CLIP reference rows (P6, scripts, about 1 GPU-hour in total)

Once the P1 seed-0 runs exist, so that the labelled-index caches are the ones training used:
```bash
python tools/export_splits.py     # splits/<setting>_s0/{lb,ulb,val,test_SEALED}.txt
python tools/clip_baselines.py    # clipzs_<setting>_s0 and clipLP_<setting>_s0
```

## C. Ported official baselines (P7 now, P8 last). You implement these; the rules below are binding.

Rows (13 settings each, seed 0, names as in `manifest.tsv`):
- **P7:** `finessl_*`, `tipadapterF_*`, `cliplora_*`, `transclip_*`.
- **P8:** `debiaspl_*`, `zeromatch_*` (lowest priority).

1. **Official code only.**
   - Use the authors' official repository: the one linked from the paper or its arXiv page. Expected locations:
     FineSSL `github.com/Gank0078/FineSSL`, Tip-Adapter `github.com/gaopengcuhk/Tip-Adapter`, CLIP-LoRA
     `github.com/MaxZanella/CLIP-LoRA`, TransCLIP `github.com/MaxZanella/transduction-for-vlms`, DebiasPL
     `github.com/frank-xwang/debiased-pseudo-labeling`.
   - Check each one against the paper before using it.
   - ZeroMatch: find the official code. If none exists, tell me and skip it. Do not write your own version.
   - Clone each into `ports/<method>/upstream` and record the commit hash.
2. **Only task adaptation, never tuning.**
   - You may change: the data loading, so it reads `splits/<setting>_s0/{lb,ulb,val}.txt`; the number of classes;
     the class names; the prompt template; logging.
   - Everything else stays at the official values for the closest official setting. For few-shot methods, use the
     k-shot config that matches 1 / 2 / 5 labels per class (with a 5-shot config at the 5-per-class settings).
     Use their own prompt template for the dataset if they have one, otherwise the `zs_prompt` of our config.
   - Backbone: CLIP ViT-B/16 with OpenAI weights. Use the same file as our witness,
     `weights/openai_clip_vit_b16_openclip.pt`, or the identical OpenAI checkpoint that the official code loads.
   - Write every change into `ports/<method>/CHANGES.md` (a diff against upstream with a one-line reason each).
     Do not copy hyper-parameters from our configs into theirs.
3. **Protocol.**
   - The labelled set is `lb.txt`. The unlabelled pool is `ulb.txt`, and only methods that use unlabelled data
     officially (FineSSL, DebiasPL, ZeroMatch) may use it. Model or epoch selection and any official search uses
     `val.txt` only.
   - TransCLIP is transductive on the evaluation set by design. Run it with support `lb.txt` and query `val.txt` for
     the validation number, and with query `test_SEALED.txt` for the sealed number.
   - Every other method evaluates the selected model once on `test_SEALED.txt`.
4. **Outputs, as `tools/clip_baselines.py` does.**
   - `logs/<name>.out` contains a line
     `FINAL_METRICS {"acc_last": <val %>, "acc_best": <val %>, "best_it": ..., "eval_split": "val", "seed": 0}`.
   - The test accuracy goes into `code/saved_models/cub_ssl_bench/<name>/SEALED_test.json` (mode 600). Never print,
     log or read it back.
   - `tools/collect.py` then includes the row.
5. **Validate each port** on `cub_200` end to end first: it runs, the val number is sane, and nothing is read from
   `test_SEALED.txt` before the final evaluation. Then run the other 12 settings.
6. **GPU sharing.** These ports may share the GPUs with the queue: lower `--per-gpu` by one slot if needed. P1–P5
   keep priority over P7. P8 starts only when everything else is finished or waiting.

## D. Allowed edits (and what needs my approval)

You may do these yourself:
- fix environment, path and data-layout problems;
- write the port adapters described in C;
- add logging;
- restart, resume or re-queue crashed runs.

Ask me first, with the reason and a diff, before you:
- change anything in `code/semilearn/algorithms/` (our methods and the USB baselines);
- change `configs/`, `data_index/`, `code/data/*/labeled_idx`, seeds or the iteration budget;
- change the manifest, except adding the rows of section C.

If you find a real bug in our code, stop the affected group and report it with the traceback. Do not silently fix
it, and never change something to make a number better.

Report as before:
- one line per finished run or row;
- after each group, `python tools/collect.py` and the group table;
- `results_bundle.tgz` when P1–P8 are done, and again when the Q groups are done.
