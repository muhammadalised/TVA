# English Experiment Log (`IAM -> ED`)

Back to [Master Experiment Overview](../EXPERIMENTS.md)

## Dataset and Method Summary

- **Tokenizer construction corpus:** IAM training split (`5,694` English handwriting lines; no ED labels used during construction)
- **Connectivity evidence:** IAM DTLR (`dominant-core-v3`, `min_count = 20`, `exact_alignment_connected_rate >= 0.5`, `145` allowed letter pairs)
- **Evaluation dataset:** ED (`2,550` seven-channel 100 Hz IMU sentence recordings from `102` writers, `501` unique labels, `78`-character alphabet, WD & WI 5-fold splits)
- **Active construction policy:** [D024](../DECISIONS.md#d024--freeze-tokenizer-construction-tvas-trainers-plus-allowed-pairs) and [D025](../DECISIONS.md#d025--bigram-segmentation-is-an-encoding-setting-for-both-sides) (`v3` tokenizers, `letters_only=True` primary linguistic partner, greedy bigram default)
- **Metric rule:** CER and WER reported from the **same epoch**, selected by lowest validation CER (earliest epoch on a tie). Historical entries below preserve their original reporting convention when noted.

## Contents

- **Main Experiments:** [2026-12-25 Drawn-bigram 5-fold control (30/30 verified, **100/100 ED folds**)](#2026-12-25--ed-5-fold-cv-size--and-compression-matched-drawn-bigram-control-3030-verified) | [2026-12-22 Complete 70-fold ED scoreboard (`tinyx`, 70/70 verified)](#2026-12-22--ed-5-fold-cv-complete-7070-subword-folds-verified-complete-scoreboard) | [2026-12-22 ED 5-fold Bigram (`hw_v3` vs `tva_original`)](#2026-12-22--ed-5-fold-cv-224-class-bigram-wd--wi-verified-handwriting-v3-vs-tva-original) | [5-fold character baseline](#2026-10-17--english-ed-character-baseline-fresh-wdwi-five-fold-reruns-completed) | [Standard linguistic Unigram](#2026-11-01--standard-linguistic-unigram-wdwi-fold-0-completed) | [Handwriting v3 Bigram, BPE, and Unigram](#2026-11-02--handwriting-v3-bigram-bpe-and-unigram-fold-0-completed) | [D024/D025 construction freeze](#2026-11-01--tokenizer-construction-frozen-on-tvas-trainers-d024-d025)
- **Ablations & Controls:** [Original unmodified TVA Bigram (`letters_only=False`)](#original-tva-linguistic-bigram-trained-on-iam--notebook-and-pre-training-audit) ([results](#2026-10-04--original-tva-on-iam-ed-fold-0-results-verified)) | [Letters-only Bigram (`letters_only=True`) & BPE v2](#2026-11-01--ed-fold-0-updated-subword-unigram-em-and-letters-only-results) | [Compression-matched controls](#2026-11-02--compression-matched-v3-bpe-and-unigram-fold-0-completed) ([Bigram/earlier](#2026-11-01--ed-fold-0-compression-matched-recognition-results)) | [Size- and compression-matched bigram draws](#2026-11-03--size-and-compression-matched-bigram-draws-completed)
- **Dataset Audit & Setup:** [ED compatibility audit & protocol](#ed-dataset-compatibility-audit--pre-training) | [Extracted-file dataset & notebooks](#2026-10-17--english-ed-extracted-file-dataset-preparation)

---
## 2026-12-25 — ED 5-fold CV: size- and compression-matched drawn-bigram control (30/30 verified)

Completed, synced, and locally verified 5-fold (`0..4`) English `IAM -> ED` runs
for all three **size- and compression-matched** drawn linguistic bigram controls
(`bigram_drawn/draw{0,1,2}`, WD & WI; **30 folds total**) on NHR@FAU `tinyx`
(`TinyGPU`, RTX 2080 Ti / RTX 3080, `torch 2.13.0+cu130`, CUDA mixed precision,
code revision `409e0a2ae68cf4364b4c817c94d5ae1711438087` on branch
`handwriting-tokenizers-v1`). This brings the verified `tinyx` ED suite to
**100/100** folds (**160/160** total including the 60 German `ScaDS.AI v2`
folds).

*(Failed initial launch note retained for traceability: arrays `1936397`–`1936402`
exited in `7–15s` with code `1:0` because the generated `*_cv_tinyx.yaml` copies
still had `idx_fold: 0` instead of `idx_fold: -1` required by `train_cv.py`.
No training ran; all 30 folds were resubmitted cleanly as arrays
`1939886`–`1939891` after updating `idx_fold: -1`.)*

**Slurm arrays (30/30 `COMPLETED`, exit code `0:0`, `01:02:38`–`01:12:43`/fold):**
`1939886` (`draw0_wd`), `1939887` (`draw0_wi`), `1939888` (`draw1_wd`),
`1939889` (`draw1_wi`), `1939890` (`draw2_wd`), `1939891` (`draw2_wi`).

**Verification:** All 30 synced folders under
`results/thesis/ed/linguistic_bigram_drawn{0,1,2}_{wd,wi}_cv_tinyx/` contain
`300` consecutive epochs (`0..299`), exact protocol YAML (`size_batch: 32`,
`lr: 0.001`, `epoch: 300`, `epoch_warmup: 30`, `aug: true`, `num_concat: 0`,
`cache: true`, `seed: 42`, `num_worker: 8`, `num_channel: 7`,
`checkpoint: null`, exact `idx_fold`, `ed_distribution`, `dir_tokenizer`), log,
metrics JSON, predictions JSON, and non-empty
`checkpoints/{best_cer,best_wer,latest}.pth` (`0` intermediate numbered `.pth`
files). All three frozen tokenizers (`224` cls, `145` letter-only bigrams,
identical SHA-256 across folds `0..4`) match `handwriting/bigram_v3`
(`d9520844`, `1.3353` IAM chars/token):
- `draw0`: `a9d4398f` (`seed=2`, `α=0.542`, `1.3355` chars/token, `61/145` shared with HW)
- `draw1`: `42d41b74` (`seed=3`, `α=0.466`, `1.3348` chars/token, `62/145` shared with HW)
- `draw2`: `73f62e2a` (`seed=4`, `α=0.496`, `1.3346` chars/token, `60/145` shared with HW)

**Metric rule:** CER and WER reported from the **same epoch**, selected by
lowest validation CER (earliest epoch on a tie). Means give equal weight to
each fold with population SD (`ddof=0`).

### 5-fold summary (`same-checkpoint @ best-CER`, 2 decimals)

Values are `mean ± SD (%)` across folds `0..4` (`ddof = 0`). Exact 4-decimal values are in the per-fold table below.

| Tokenizer | Variant | #Classes | WD CER | WD WER | WI CER | WI WER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Bigram** | Handwriting (`v3`) | 224 | **24.49 ± 0.71** | **64.85 ± 0.99** | **16.78 ± 2.06** | **45.67 ± 2.98** |
| | Drawn 0 (`1.3355` c/tok) | 224 | 25.99 ± 0.85 | 66.37 ± 1.73 | 17.32 ± 2.08 | 46.10 ± 2.76 |
| | Drawn 1 (`1.3348` c/tok) | 224 | 26.86 ± 0.65 | 67.81 ± 1.64 | 17.08 ± 2.21 | 45.83 ± 3.01 |
| | Drawn 2 (`1.3346` c/tok) | 224 | 26.74 ± 1.35 | 67.71 ± 2.51 | 18.28 ± 2.12 | 48.28 ± 2.96 |
| | *3-draw per-fold avg* | 224 | *26.53 ± 0.81* | *67.30 ± 1.83* | *17.56 ± 2.12* | *46.74 ± 2.86* |
| | *Ref: `bigram_letters`* | 224 | *30.53 ± 1.83* | *69.98 ± 3.21* | *19.33 ± 2.39* | *49.11 ± 3.15* |

#### Paired differences (`HW Bigram v3 − Control`, negative = HW better)

| Comparison | WD Δ CER | WD Δ WER | WI Δ CER | WI Δ WER |
| --- | ---: | ---: | ---: | ---: |
| HW vs. Drawn 0 | **−1.50 (5/5)** | −1.52 (4/5) | −0.53 (4/5) | −0.43 (4/5) |
| HW vs. Drawn 1 | **−2.37 (5/5)** | −2.96 (4/5) | −0.30 (4/5) | −0.17 (3/5) |
| HW vs. Drawn 2 | **−2.25 (5/5)** | −2.86 (4/5) | **−1.50 (5/5)** | **−2.61 (5/5)** |
| *HW vs. 3-draw avg* | ***−2.04 (5/5)*** | ***−2.45 (4/5)*** | ***−0.78 (5/5)*** | ***−1.07 (5/5)*** |
| *HW vs. `bigram_letters`* | *−6.04 (5/5)* | *−5.13 (5/5)* | *−2.54 (5/5)* | *−3.45 (5/5)* |

- **Main finding:** When **both** vocabulary size (`224` cls) and IAM
  compression (`~1.335` chars/token) are matched simultaneously, `HW Bigram v3`
  beats **all 3/3 drawn controls** on both WD and WI, on both mean CER and
  mean WER. Against the per-fold 3-draw average, HW wins **10/10 folds on CER**
  (`5/5` WD, `5/5` WI) and **9/10 folds on WER** (`4/5` WD, `5/5` WI). Across
  all 30 pooled draw-fold pairs, HW wins **28/30 CER** (`15/15` WD, `13/15` WI)
  and **24/30 WER** (`12/15` WD, `12/15` WI).
- **Gap decomposition:** Matching compression explains roughly **4.00 pp** of
  the `6.04 pp` equal-size WD CER gap (leaving **`2.04 pp`** for ink
  connectivity) and roughly **1.77 pp** of the `2.54 pp` WI CER gap (leaving
  **`0.78 pp`** on unseen writers).
- **Remaining caveats:** Compression is matched on IAM rather than exact per-token
  ED frequencies; formal significance testing over the correlated folds/draws
  and error/mechanism analysis from saved predictions remain open.

### Per-fold details (`same-checkpoint @ best-CER`)

| Variant | Fold | WD CER | WD WER | WI CER | WI WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Drawn 0** | 0 | 25.7224 | 66.2547 | 17.1873 | 45.2130 |
|  | 1 | 24.6032 | 65.2131 | 19.2401 | 48.5751 |
|  | 2 | 25.8885 | 64.0020 | 16.2395 | 46.5087 |
|  | 3 | 27.0812 | 67.3579 | 14.0999 | 41.2963 |
|  | 4 | 26.6670 | 69.0302 | 19.8276 | 48.8957 |
| | *Mean ± SD* | *25.99 ± 0.85* | *66.37 ± 1.73* | *17.32 ± 2.08* | *46.10 ± 2.76* |
| **Drawn 1** | 0 | 27.4381 | 68.8071 | 16.7586 | 44.3108 |
|  | 1 | 26.4877 | 67.1318 | 19.7576 | 50.2799 |
|  | 2 | 25.7477 | 64.9263 | 15.7895 | 45.9990 |
|  | 3 | 27.3143 | 69.5779 | 13.8135 | 41.2434 |
|  | 4 | 27.3186 | 68.5955 | 19.2942 | 47.3292 |
| | *Mean ± SD* | *26.86 ± 0.65* | *67.81 ± 1.64* | *17.08 ± 2.21* | *45.83 ± 3.01* |
| **Drawn 2** | 0 | 28.2630 | 70.2579 | 18.1176 | 47.5689 |
|  | 1 | 26.1328 | 65.4124 | 19.9720 | 50.6870 |
|  | 2 | 24.5035 | 64.2518 | 17.4191 | 48.8022 |
|  | 3 | 27.8971 | 70.4562 | 14.9056 | 42.9894 |
|  | 4 | 26.8973 | 68.1608 | 20.9992 | 51.3354 |
| | *Mean ± SD* | *26.74 ± 1.35* | *67.71 ± 2.51* | *18.28 ± 2.12* | *48.28 ± 2.96* |

<details>
<summary>Run provenance (GPU, epochs, indep. best WER, ep-299, SHA-256)</summary>

| Condition | Fold | GPU | Elapsed | Best ep | Indep. WER (ep) | ep-299 CER / WER | Metrics SHA | Config SHA |
| --- | ---: | --- | --- | ---: | --- | --- | --- | --- |
| Drawn 0 WD | 0 | RTX 2080 Ti | 01:07:12 | 282 | 66.0935 (249) | 25.8166 / 66.3353 | `a232c363` | `087603dc` |
| Drawn 0 WD | 1 | RTX 2080 Ti | 01:05:52 | 160 | 63.5684 (250) | 24.8142 / 64.5652 | `a8b5715f` | `3f7b9613` |
| Drawn 0 WD | 2 | RTX 2080 Ti | 01:05:46 | 257 | 63.5773 (245) | 26.0435 / 63.9520 | `c7f60723` | `96ed6433` |
| Drawn 0 WD | 3 | RTX 2080 Ti | 01:05:49 | 164 | 66.1869 (243) | 27.3546 / 66.7724 | `726e74bd` | `c4122df3` |
| Drawn 0 WD | 4 | RTX 2080 Ti | 01:06:37 | 136 | 67.9707 (243) | 27.0197 / 68.8400 | `570e5f34` | `ecf3b8ac` |
| Drawn 0 WI | 0 | RTX 2080 Ti | 01:03:22 | 256 | 45.1378 (258) | 17.3469 / 45.5388 | `35496107` | `0d20409b` |
| Drawn 0 WI | 1 | RTX 2080 Ti | 01:02:38 | 274 | 48.1679 (276) | 19.2727 / 48.3715 | `e0980431` | `48474cb9` |
| Drawn 0 WI | 2 | RTX 2080 Ti | 01:03:53 | 271 | 46.4577 (289) | 16.3722 / 46.5341 | `5818b2ed` | `c83e7c22` |
| Drawn 0 WI | 3 | RTX 2080 Ti | 01:04:15 | 274 | 41.1640 (249) | 14.2795 / 41.6402 | `8b985e85` | `28f9a761` |
| Drawn 0 WI | 4 | RTX 2080 Ti | 01:04:06 | 275 | 48.7930 (260) | 19.8752 / 48.9214 | `2ca09d82` | `02d99af9` |
| Drawn 1 WD | 0 | RTX 2080 Ti | 01:05:29 | 247 | 68.0279 (202) | 27.6597 / 68.6459 | `3add28c1` | `fe2f2cd4` |
| Drawn 1 WD | 1 | RTX 3080 | 01:08:48 | 148 | 65.5370 (292) | 26.7706 / 65.6616 | `7435ecb3` | `4d6fa57f` |
| Drawn 1 WD | 2 | RTX 3080 | 01:07:41 | 259 | 64.9263 (259) | 25.8322 / 65.6008 | `77e2890f` | `a0680b28` |
| Drawn 1 WD | 3 | RTX 3080 | 01:06:51 | 138 | 66.9432 (208) | 27.6326 / 67.7482 | `4a4d485c` | `be7530be` |
| Drawn 1 WD | 4 | RTX 2080 Ti | 01:06:32 | 238 | 68.5955 (238) | 27.8967 / 69.2203 | `c9c1a42a` | `59b2fe04` |
| Drawn 1 WI | 0 | RTX 3080 | 01:05:20 | 280 | 44.1855 (273) | 16.8225 / 44.3358 | `9bdf6ac1` | `72651fd5` |
| Drawn 1 WI | 1 | RTX 3080 | 01:11:58 | 274 | 49.6183 (279) | 19.7622 / 49.8728 | `1458d4b2` | `7477727a` |
| Drawn 1 WI | 2 | RTX 2080 Ti | 01:05:33 | 277 | 45.8206 (272) | 15.8653 / 45.9480 | `33edfce0` | `9075ff01` |
| Drawn 1 WI | 3 | RTX 3080 | 01:06:38 | 229 | 40.9788 (263) | 14.0222 / 41.3757 | `d5426330` | `815d23e4` |
| Drawn 1 WI | 4 | RTX 2080 Ti | 01:07:41 | 264 | 47.3292 (264) | 19.3418 / 47.5090 | `36f3d5a6` | `3a6f79a4` |
| Drawn 2 WD | 0 | RTX 2080 Ti | 01:09:18 | 169 | 68.6728 (250) | 28.5600 / 69.3444 | `bcdf0302` | `55a03344` |
| Drawn 2 WD | 1 | RTX 3080 | 01:05:28 | 180 | 64.5402 (252) | 26.5548 / 65.0137 | `8226b2a0` | `bc0cae84` |
| Drawn 2 WD | 2 | RTX 3080 | 01:09:02 | 212 | 63.8271 (241) | 25.1232 / 64.7265 | `512b5c54` | `c06193f4` |
| Drawn 2 WD | 3 | RTX 3080 | 01:12:43 | 160 | 68.8949 (203) | 28.1885 / 69.6511 | `eea54eaa` | `d72101eb` |
| Drawn 2 WD | 4 | RTX 2080 Ti | 01:10:42 | 205 | 67.0470 (141) | 27.2059 / 67.7805 | `65f35727` | `a6fd22e9` |
| Drawn 2 WI | 0 | RTX 3080 | 01:09:43 | 267 | 47.5689 (267) | 18.4869 / 48.1454 | `0237c322` | `fd969b5f` |
| Drawn 2 WI | 1 | RTX 3080 | 01:06:42 | 272 | 50.6107 (274) | 20.0513 / 50.9669 | `9712c04d` | `e1ea2ed1` |
| Drawn 2 WI | 2 | RTX 2080 Ti | 01:05:33 | 270 | 48.4200 (253) | 17.5470 / 48.9806 | `fd02e351` | `6e24f4c3` |
| Drawn 2 WI | 3 | RTX 3080 | 01:06:48 | 265 | 42.5132 (243) | 15.0464 / 43.0159 | `b4c85eaf` | `a8a17696` |
| Drawn 2 WI | 4 | RTX 3080 | 01:07:09 | 275 | 51.1556 (241) | 21.1040 / 51.7720 | `e8890cf9` | `40d9c6c3` |

</details>

---
## 2026-12-22 — ED 5-fold CV: complete 70/70 subword folds verified (complete scoreboard)

Completed, synced, and locally verified the remaining **50/50** English
`IAM -> ED` 5-fold (`0..4`) subword folds on NHR@FAU `tinyx` (`TinyGPU`, RTX
2080 Ti / RTX 3080, `torch 2.13.0+cu130`, CUDA mixed precision, code revision
`409e0a2ae68cf4364b4c817c94d5ae1711438087` on branch
`handwriting-tokenizers-v1`): matched D024 `linguistic_bigram_letters`
(`letters_only=True`), BPE (`handwriting_bpe_v3` vs. `linguistic_bpe_v2`), and
Unigram (`handwriting_unigram_v3` vs. `linguistic_unigram_v2`), each on WD & WI.

Combined with the 20 Bigram folds verified earlier the same day, **all 70/70**
English `ED` subword 5-fold CV runs are verified locally: every fold contains
`300` consecutive epochs (`0..299`), exact protocol YAML (`size_batch: 32`,
`lr: 0.001`, `epoch: 300`, `epoch_warmup: 30`, `aug: true`, `num_concat: 0`,
`cache: true`, `seed: 42`, `num_worker: 8`, `num_channel: 7`,
`checkpoint: null`, exact `idx_fold`, `ed_distribution`, `dir_tokenizer`),
log, metrics JSON, predictions JSON, and non-empty
`checkpoints/{best_cer,best_wer,latest}.pth` (`0` intermediate numbered `.pth`
files). All 7 frozen tokenizers have **`224` classes** and identical SHA-256
across folds `0..4`.

**Slurm arrays (50/50 `COMPLETED`, exit code `0:0`, `01:02:16`–`01:14:47`/fold):**
`1935995` (`linguistic_bigram_letters_wd`), `1935996`
(`linguistic_bigram_letters_wi`), `1936033` (`handwriting_bpe_v3_wd`),
`1936034` (`linguistic_bpe_v2_wd`), `1936035` (`handwriting_bpe_v3_wi`),
`1936036` (`linguistic_bpe_v2_wi`), `1936037` (`handwriting_unigram_v3_wd`),
`1936038` (`linguistic_unigram_v2_wd`), `1936039`
(`handwriting_unigram_v3_wi`), `1936040` (`linguistic_unigram_v2_wi`).

**Tokenizer SHA-256 prefixes (identical across folds `0..4`, all `224` cls):**
`handwriting/bigram_v3` `d9520844`, `linguistic/bigram_letters` `d4aed8b0`,
`linguistic/bigram` (`letters_only=False`) `796a676b`, `handwriting/bpe_v3`
`c20e029e`, `linguistic/bpe` `f0a4cd51`, `handwriting/unigram_v3` `e9887467`,
`linguistic/unigram` `3f2b8cc9`.

**Metric rule:** CER and WER reported from the **same epoch**, selected by
lowest validation CER (earliest epoch on a tie). Aggregate values are
equal-weight means over five folds with population SD (`ddof=0`).

### Complete 70-fold English `IAM -> ED` scoreboard (vs. Character baseline)

Values are `mean ± SD (%)` across folds `0..4` (`ddof = 0`), same-checkpoint at best-CER epoch, rounded to 2 decimals. **Bold** marks the better score within each matched `HW` vs. `Ling` pair (not vs. Character). Exact 4-decimal values are in the per-fold tables below.

| Tokenizer | Variant | #Classes | WD CER | WD WER | WI CER | WI WER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Character** | Baseline (`B0`, workstation) | 79 | 15.99 ± 0.40 | 54.61 ± 1.49 | 13.17 ± 2.50 | 42.01 ± 3.69 |
| **Bigram** | Handwriting (`v3`) | 224 | **24.49 ± 0.71** | **64.85 ± 0.99** | **16.78 ± 2.06** | **45.67 ± 2.98** |
| | Linguistic (`letters_only`) | 224 | 30.53 ± 1.83 | 69.98 ± 3.21 | 19.33 ± 2.39 | 49.11 ± 3.15 |
| | *Ref: `tva_original` (all chars)* | 224 | *35.32 ± 1.14* | *80.34 ± 1.71* | *22.10 ± 2.63* | *54.57 ± 3.69* |
| **BPE** | Handwriting (`v3`) | 224 | **25.30 ± 1.11** | **65.50 ± 1.96** | **17.30 ± 2.09** | 46.38 ± 3.02 |
| | Linguistic (`v2`) | 224 | 28.61 ± 1.96 | 67.64 ± 2.90 | 17.92 ± 1.40 | **45.93 ± 1.75** |
| **Unigram** | Handwriting (`v3`) | 224 | **23.68 ± 0.88** | **63.98 ± 1.09** | **15.73 ± 2.13** | **43.72 ± 3.37** |
| | Linguistic (`v2`) | 224 | 29.47 ± 1.48 | 69.35 ± 2.03 | 17.60 ± 2.13 | 45.76 ± 2.87 |

#### Paired differences (`HW − Ling`, negative = HW better)

| Tokenizer | WD Δ CER | WD Δ WER | WI Δ CER | WI Δ WER |
| --- | ---: | ---: | ---: | ---: |
| **Bigram** | **−6.04 (5/5)** | **−5.13 (5/5)** | **−2.54 (5/5)** | **−3.45 (5/5)** |
| **BPE** | **−3.31 (5/5)** | **−2.14 (4/5)** | **−0.62 (3/5)** | +0.44 (2/5) |
| **Unigram** | **−5.79 (5/5)** | **−5.37 (5/5)** | **−1.87 (5/5)** | **−2.04 (4/5)** |

- **Matched D024 comparison:** Handwriting beats the matched `letters_only=True`
  Linguistic baseline on mean CER in **all 6/6 comparisons** (5/5 folds in 5 of
  6 pairs; 3/5 in BPE WI) and on mean WER in **5/6 comparisons** (Ling BPE WI
  leads WER by `0.4429` pp). **HW Unigram `v3`** achieves the lowest subword
  CER and WER on both WD and WI.
- **Character baseline comparison:** All 224-class subword tokenizers still
  trail the 79-class Character baseline on ED (WD `15.99%` / `54.61%`; WI
  `13.17%` / `42.01%`).
- **Interpretation caveat:** Equal-size (`224`-class) Linguistic tokenizers
  compress IAM/ED text more aggressively than Handwriting tokenizers; fold-0
  compression-matched controls (`bigram_matched`, `bpe_matched_v3`,
  `unigram_matched_v3`) previously inverted 5 of 6 comparisons (leaving only HW
  Bigram WI ahead). Compression-matched / drawn 5-fold controls and error
  analysis remain pending before making causal claims about connectivity alone.
- **Folder naming note:** `v3` (Handwriting) vs. `v2` (Linguistic) reflects
  only how many historical rebuilds each side underwent; both use the same
  D024/D025 frozen trainers on the identical IAM split (`5,694` lines).

### Per-fold details for the 50 newly verified folds (`same-checkpoint @ best-CER`)

| Variant | Fold | WD CER | WD WER | WI CER | WI WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Ling Bigram (`letters_only`)** | 0 | 32.9672 | 73.9656 | 18.9475 | 47.6190 |
|  | 1 | 29.2736 | 66.7830 | 20.8811 | 51.5267 |
|  | 2 | 27.7619 | 65.7257 | 17.0070 | 47.2987 |
|  | 3 | 30.9230 | 70.9197 | 16.7500 | 45.2116 |
|  | 4 | 31.7133 | 72.5075 | 23.0520 | 53.9034 |
| | *Mean ± SD* | *30.53 ± 1.83* | *69.98 ± 3.21* | *19.33 ± 2.39* | *49.11 ± 3.15* |
| **HW BPE `v3`** | 0 | 25.2086 | 65.1263 | 17.3013 | 46.1153 |
|  | 1 | 24.6128 | 62.5467 | 19.1049 | 48.4987 |
|  | 2 | 24.4988 | 64.7514 | 16.1258 | 46.9419 |
|  | 3 | 27.4712 | 68.4069 | 14.0659 | 40.8201 |
|  | 4 | 24.7318 | 66.6667 | 19.9133 | 49.5121 |
| | *Mean ± SD* | *25.30 ± 1.11* | *65.50 ± 1.96* | *17.30 ± 2.09* | *46.38 ± 3.02* |
| **Ling BPE `v2`** | 0 | 28.2206 | 66.7383 | 16.6537 | 43.5589 |
|  | 1 | 27.7008 | 65.4373 | 18.7226 | 46.4631 |
|  | 2 | 26.9308 | 64.7265 | 17.7318 | 47.9613 |
|  | 3 | 32.4338 | 72.8714 | 16.3326 | 44.2328 |
|  | 4 | 27.7693 | 68.4053 | 20.1515 | 47.4576 |
| | *Mean ± SD* | *28.61 ± 1.96* | *67.64 ± 2.90* | *17.92 ± 1.40* | *45.93 ± 1.75* |
| **HW Unigram `v3`** | 0 | 23.3467 | 64.3740 | 15.3860 | 42.7820 |
|  | 1 | 23.3565 | 63.2445 | 17.4545 | 45.5216 |
|  | 2 | 23.2687 | 62.7280 | 15.4626 | 45.7187 |
|  | 3 | 25.4270 | 65.8697 | 12.1147 | 37.5661 |
|  | 4 | 22.9974 | 63.6783 | 18.2559 | 47.0211 |
| | *Mean ± SD* | *23.68 ± 0.88* | *63.98 ± 1.09* | *15.73 ± 2.13* | *43.72 ± 3.37* |
| **Ling Unigram `v2`** | 0 | 31.9255 | 70.7953 | 17.8485 | 45.6892 |
|  | 1 | 28.0940 | 67.1318 | 18.9744 | 47.5064 |
|  | 2 | 27.7853 | 66.6750 | 16.3343 | 45.5912 |
|  | 3 | 29.8875 | 71.5540 | 14.3523 | 40.7143 |
|  | 4 | 29.6409 | 70.5786 | 20.5134 | 49.3066 |
| | *Mean ± SD* | *29.47 ± 1.48* | *69.35 ± 2.03* | *17.60 ± 2.13* | *45.76 ± 2.87* |

<details>
<summary>Run provenance (GPU, epochs, indep. best WER, ep-299, SHA-256)</summary>

| Condition | Fold | GPU | Elapsed | Best ep | Indep. WER (ep) | ep-299 CER / WER | Metrics SHA | Config SHA |
| --- | ---: | --- | --- | ---: | --- | --- | --- | --- |
| Ling Bigram (`letters_only`) WD | 0 | RTX 2080 Ti | 01:08:13 | 178 | 71.8700 (219) | 33.3962 / 72.2461 | `21ca7a1c` | `e3c2a0db` |
| Ling Bigram (`letters_only`) WD | 1 | RTX 2080 Ti | 01:03:17 | 252 | 66.7830 (252) | 29.7914 / 67.3063 | `0221e580` | `3dec0a54` |
| Ling Bigram (`letters_only`) WD | 2 | RTX 3080 | 01:08:29 | 261 | 65.5009 (222) | 27.9825 / 65.9505 | `623a77cd` | `db4a839a` |
| Ling Bigram (`letters_only`) WD | 3 | RTX 3080 | 01:08:34 | 230 | 69.8219 (227) | 31.1875 / 70.6758 | `94612520` | `33275a58` |
| Ling Bigram (`letters_only`) WD | 4 | RTX 2080 Ti | 01:02:26 | 213 | 71.0676 (255) | 31.9779 / 71.5838 | `c22c7508` | `bcae4bff` |
| Ling Bigram (`letters_only`) WI | 0 | RTX 2080 Ti | 01:04:28 | 273 | 47.6190 (273) | 19.0205 / 47.8697 | `5a356ee9` | `56dc7cff` |
| Ling Bigram (`letters_only`) WI | 1 | RTX 3080 | 01:11:32 | 269 | 51.0941 (282) | 21.0816 / 51.3486 | `248f2358` | `00da8b58` |
| Ling Bigram (`letters_only`) WI | 2 | RTX 2080 Ti | 01:04:06 | 282 | 47.1458 (265) | 17.1396 / 47.5790 | `9dde5a65` | `1adcffe4` |
| Ling Bigram (`letters_only`) WI | 3 | RTX 3080 | 01:10:41 | 255 | 44.8413 (274) | 16.9830 / 45.3704 | `e1e9352f` | `267c23b3` |
| Ling Bigram (`letters_only`) WI | 4 | RTX 3080 | 01:07:50 | 259 | 53.8007 (254) | 23.0949 / 53.9291 | `44098ad2` | `8fc0d080` |
| HW BPE `v3` WD | 0 | RTX 2080 Ti | 01:06:23 | 208 | 64.7770 (287) | 25.3500 / 64.9382 | `d9ca8f1c` | `466cc147` |
| HW BPE `v3` WD | 1 | RTX 3080 | 01:07:43 | 275 | 62.1231 (282) | 24.7183 / 62.3972 | `5d7977c5` | `46e0acef` |
| HW BPE `v3` WD | 2 | RTX 3080 | 01:06:48 | 130 | 62.6530 (194) | 24.7148 / 63.2775 | `9bcf9cd3` | `db143687` |
| HW BPE `v3` WD | 3 | RTX 3080 | 01:10:52 | 192 | 67.5531 (232) | 27.8029 / 68.1386 | `16d63acf` | `da6b349a` |
| HW BPE `v3` WD | 4 | RTX 3080 | 01:10:28 | 147 | 65.3083 (233) | 25.0845 / 65.7430 | `2c4fb3fd` | `2b47ae64` |
| Ling BPE `v2` WD | 0 | RTX 3080 | 01:11:06 | 285 | 66.2278 (263) | 28.2677 / 66.3890 | `24fa2a73` | `fe47b2a2` |
| Ling BPE `v2` WD | 1 | RTX 2080 Ti | 01:09:13 | 269 | 64.9888 (255) | 27.9597 / 65.7114 | `a823613a` | `24b5a0c7` |
| Ling BPE `v2` WD | 2 | RTX 2080 Ti | 01:07:34 | 195 | 64.4267 (212) | 27.0905 / 64.6265 | `8fbbf549` | `704b4ffb` |
| Ling BPE `v2` WD | 3 | RTX 2080 Ti | 01:03:46 | 191 | 72.7982 (192) | 32.9000 / 73.4325 | `74d11dde` | `78e4e99f` |
| Ling BPE `v2` WD | 4 | RTX 2080 Ti | 01:07:18 | 147 | 66.6667 (263) | 28.3622 / 67.0198 | `d56b92f4` | `1f778912` |
| HW BPE `v3` WI | 0 | RTX 2080 Ti | 01:02:16 | 261 | 45.6642 (248) | 17.4381 / 45.8647 | `f36a21e8` | `d7985cf5` |
| HW BPE `v3` WI | 1 | RTX 2080 Ti | 01:03:55 | 297 | 48.2697 (278) | 19.1096 / 48.4987 | `c6cda76a` | `31841324` |
| HW BPE `v3` WI | 2 | RTX 2080 Ti | 01:03:52 | 251 | 46.3812 (285) | 16.2395 / 46.5596 | `b9c64a3d` | `0db56f1e` |
| HW BPE `v3` WI | 3 | RTX 2080 Ti | 01:04:29 | 253 | 40.6614 (264) | 14.2989 / 40.8201 | `a81c6133` | `3f59c7bd` |
| HW BPE `v3` WI | 4 | RTX 3080 | 01:12:24 | 233 | 48.6646 (258) | 19.9181 / 49.2039 | `ae860eb9` | `1a9f2377` |
| Ling BPE `v2` WI | 0 | RTX 3080 | 01:13:42 | 270 | 43.3083 (268) | 16.8590 / 43.6341 | `d95cf62c` | `311971ad` |
| Ling BPE `v2` WI | 1 | RTX 3080 | 01:11:22 | 285 | 46.4631 (285) | 18.7552 / 46.7176 | `1a6e129f` | `6172dfc3` |
| Ling BPE `v2` WI | 2 | RTX 3080 | 01:13:40 | 253 | 47.7574 (279) | 17.9876 / 48.2416 | `e367f341` | `c114ae1c` |
| Ling BPE `v2` WI | 3 | RTX 2080 Ti | 01:06:08 | 244 | 44.1005 (278) | 16.7112 / 44.7619 | `30580131` | `a02d10a8` |
| Ling BPE `v2` WI | 4 | RTX 2080 Ti | 01:07:43 | 276 | 47.2008 (289) | 20.3039 / 47.5090 | `c2ad3f62` | `073915ca` |
| HW Unigram `v3` WD | 0 | RTX 2080 Ti | 01:07:00 | 175 | 63.0844 (252) | 23.5635 / 63.4605 | `9f4f35ca` | `679a4570` |
| HW Unigram `v3` WD | 1 | RTX 2080 Ti | 01:06:33 | 243 | 62.3972 (269) | 23.7209 / 62.8707 | `83877dae` | `f6711086` |
| HW Unigram `v3` WD | 2 | RTX 2080 Ti | 01:07:15 | 259 | 62.5531 (250) | 23.5316 / 63.3775 | `19e07d19` | `342dca76` |
| HW Unigram `v3` WD | 3 | RTX 2080 Ti | 01:07:09 | 227 | 64.9915 (247) | 25.8125 / 65.5770 | `0d7cb833` | `193ae4b9` |
| HW Unigram `v3` WD | 4 | RTX 2080 Ti | 01:05:25 | 233 | 62.9720 (197) | 23.3453 / 64.1402 | `27b324af` | `4a088c28` |
| Ling Unigram `v2` WD | 0 | RTX 2080 Ti | 01:10:17 | 241 | 70.7953 (241) | 32.2083 / 71.0102 | `2cfda0fc` | `349ac817` |
| Ling Unigram `v2` WD | 1 | RTX 2080 Ti | 01:05:52 | 149 | 65.8610 (189) | 28.4584 / 66.7331 | `fa1b016d` | `188690cc` |
| Ling Unigram `v2` WD | 2 | RTX 2080 Ti | 01:06:31 | 167 | 65.6757 (172) | 28.1375 / 66.1754 | `a81cda9e` | `9b7d70b6` |
| Ling Unigram `v2` WD | 3 | RTX 2080 Ti | 01:05:17 | 136 | 69.5535 (242) | 30.2058 / 70.5050 | `5645ca70` | `c2aa4635` |
| Ling Unigram `v2` WD | 4 | RTX 2080 Ti | 01:04:49 | 205 | 69.5463 (249) | 30.2484 / 70.0353 | `bb65d8ac` | `f55965e8` |
| HW Unigram `v3` WI | 0 | RTX 2080 Ti | 01:05:50 | 266 | 42.6065 (285) | 15.6140 / 42.8571 | `151fb0c3` | `1d2b9c59` |
| HW Unigram `v3` WI | 1 | RTX 2080 Ti | 01:03:51 | 270 | 45.5216 (270) | 17.6690 / 46.0814 | `3920fb81` | `1546ac94` |
| HW Unigram `v3` WI | 2 | RTX 2080 Ti | 01:07:35 | 261 | 45.0815 (281) | 15.5431 / 45.1325 | `2406edcc` | `870cecf4` |
| HW Unigram `v3` WI | 3 | RTX 2080 Ti | 01:05:52 | 266 | 37.1693 (276) | 12.1924 / 37.3545 | `955e2b27` | `41e3a1aa` |
| HW Unigram `v3` WI | 4 | RTX 2080 Ti | 01:05:48 | 283 | 46.8413 (276) | 18.3130 / 46.9183 | `d237b716` | `edc8788c` |
| Ling Unigram `v2` WI | 0 | RTX 2080 Ti | 01:05:05 | 261 | 45.6892 (261) | 18.0628 / 46.1654 | `f485d500` | `8091f923` |
| Ling Unigram `v2` WI | 1 | RTX 2080 Ti | 01:05:32 | 271 | 47.2519 (281) | 19.0909 / 47.6336 | `0763fdb6` | `d68e0a99` |
| Ling Unigram `v2` WI | 2 | RTX 2080 Ti | 01:14:47 | 270 | 45.5657 (266) | 16.4527 / 45.8970 | `970f71b7` | `88c10b82` |
| Ling Unigram `v2` WI | 3 | RTX 2080 Ti | 01:08:29 | 251 | 40.2381 (285) | 14.4396 / 40.2910 | `78ac6b8d` | `7f44731e` |
| Ling Unigram `v2` WI | 4 | RTX 2080 Ti | 01:04:58 | 254 | 49.2553 (288) | 20.6087 / 49.3066 | `0b4195cf` | `8c21b750` |

</details>

---
## 2026-12-22 — ED 5-fold CV: 224-class Bigram WD & WI verified (Handwriting `v3` vs. `tva_original`)

Completed fresh 5-fold (`0..4`) English `IAM -> ED` 224-class Bigram runs for
`handwriting_bigram_v3` and unmodified `tva_original` (`letters_only=False`) on
both WD and WI splits (20 folds total) on NHR@FAU `tinyx` (`TinyGPU`, RTX 2080
Ti / RTX 3080, `torch 2.13.0+cu130`, CUDA mixed precision, code revision
`409e0a2ae68cf4364b4c817c94d5ae1711438087` on branch `handwriting-tokenizers-v1`).

All 20 folds were synced to WSL under
`results/thesis/ed/{handwriting_bigram_v3,tva_original}_{wd,wi}_cv_tinyx/` and
verified locally: every fold contains `300` consecutive epochs (`0..299`),
saved config YAML, log, metrics JSON, predictions JSON, and non-empty
`checkpoints/{best_cer,best_wer,latest}.pth`. Intermediate numbered `.pth`
checkpoints were excluded from sync (`0` present).

> **Important D024 caveat:** `tva_original_{wd,wi}_cv_tinyx` loaded
> `artifacts/tokenizers/ed/linguistic/bigram/{0..4}.json` (`letters_only=False`,
> unmodified TVA trainer). It is **not** the primary matched linguistic partner
> for `handwriting_bigram_v3`. That matched partner (`letters_only=True`,
> `artifacts/tokenizers/ed/linguistic/bigram_letters/`, config
> `configs/thesis/ed/letters_only/bigram_linguistic_letters_{wd,wi}.yaml`) plus
> ED BPE and Unigram 5-fold CV (50 folds total) remain pending.

**Protocol (matched across all 20 folds):** `blconv_b + bilstm_b + CTC`, 7
channels, `224` output classes (incl. blank), `size_batch: 32`, `lr: 0.001`,
`epoch: 300`, `epoch_warmup: 30`, `aug: true`, `num_concat: 0`, `cache: true`,
`seed: 42`, `num_worker: 8`, `PYTHONHASHSEED=42`, `MPLBACKEND=Agg`, fresh
initialization (`checkpoint: null`). Tokenizer files are identical across folds
`0..4` (`bigram_v3`: SHA-256 prefix `D9520844`; `linguistic/bigram`:
`796A676B`; `linguistic/bigram_letters` pending: `D4AED8B0`).

**Slurm arrays:** `1935640` (`handwriting_bigram_v3_wd`), `1935641`
(`tva_original_wd`), `1935642` (`handwriting_bigram_v3_wi`), `1935643`
(`tva_original_wi`) — all 20/20 `COMPLETED`, exit code `0:0`, elapsed
`01:02:28`–`01:13:35` per fold (`3.5–4.5 GB` VRAM).

**Metric rule:** CER and WER reported from the **same epoch**, selected by
lowest validation CER (earliest epoch on a tie). Aggregate values are
equal-weight means over five folds with population SD (`ddof=0`).

### 5-fold summary (`same-checkpoint @ best-CER`, vs. Character baseline)

| Tokenizer | Variant | #Classes | WD CER | WD WER | WI CER | WI WER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Character** | Baseline (`B0`, workstation) | 79 | 15.99 ± 0.40 | 54.61 ± 1.49 | 13.17 ± 2.50 | 42.01 ± 3.69 |
| **Bigram** | `handwriting_bigram_v3` (`tinyx`) | 224 | **24.49 ± 0.71** | **64.85 ± 0.99** | **16.78 ± 2.06** | **45.67 ± 2.98** |
| | `tva_original` (`letters_only=False`) | 224 | 35.32 ± 1.14 | 80.34 ± 1.71 | 22.10 ± 2.63 | 54.57 ± 3.69 |

- Both 224-class bigrams trail the 79-class Character baseline on WD and WI.
- Compared to unmodified `tva_original` (`letters_only=False`),
  `handwriting_bigram_v3` reduces mean CER by **−10.8333 pp** (WD, 5/5 folds)
  and **−5.3204 pp** (WI, 5/5 folds), and reduces mean WER by **−15.4967 pp**
  (WD) and **−8.9091 pp** (WI). The fair D024 comparison waits for
  `bigram_linguistic_letters_{wd,wi}` (`letters_only=True`).

### Per-fold details (`same-checkpoint @ best-CER`)

| Variant | Fold | WD CER | WD WER | WI CER | WI WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| **HW Bigram v3** | 0 | 25.4678 | 65.2875 | 16.1612 | 43.7845 |
|  | 1 | 23.2798 | 62.9205 | 19.4359 | 49.6183 |
|  | 2 | 24.3533 | 65.0262 | 15.4768 | 46.2793 |
|  | 3 | 24.7321 | 65.7721 | 13.9883 | 41.0582 |
|  | 4 | 24.6093 | 65.2268 | 18.8607 | 47.5860 |
| | *Mean ± SD* | *24.49 ± 0.71* | *64.85 ± 0.99* | *16.78 ± 2.06* | *45.67 ± 2.98* |
| **`tva_original`** | 0 | 35.1827 | 80.9242 | 20.7351 | 52.8070 |
|  | 1 | 33.3062 | 77.8221 | 23.8275 | 55.9033 |
|  | 2 | 35.3162 | 79.4904 | 21.3842 | 56.1672 |
|  | 3 | 36.2308 | 80.4586 | 18.4682 | 48.5185 |
|  | 4 | 36.5734 | 83.0209 | 26.1097 | 59.4761 |
| | *Mean ± SD* | *35.32 ± 1.14* | *80.34 ± 1.71* | *22.10 ± 2.63* | *54.57 ± 3.69* |

<details>
<summary>Run provenance (GPU, epochs, indep. best WER, ep-299, SHA-256)</summary>

| Condition | Fold | GPU | Elapsed | Best ep | Indep. WER (ep) | ep-299 CER / WER | Metrics SHA | Config SHA |
| --- | ---: | --- | --- | ---: | --- | --- | --- | --- |
| HW Bigram v3 WD | 0 | RTX 2080 Ti | 01:06:12 | 282 | 65.1263 (256) | 25.5291 / 65.4756 | `5ebf9270` | `7dc85d6b` |
| HW Bigram v3 WD | 1 | RTX 2080 Ti | 01:05:17 | 226 | 62.0483 (198) | 23.6490 / 62.5966 | `eeda1c70` | `be546b28` |
| HW Bigram v3 WD | 2 | RTX 3080 | 01:13:35 | 213 | 64.2768 (231) | 24.7429 / 64.8014 | `5c4f2ec0` | `2c9dde12` |
| HW Bigram v3 WD | 3 | RTX 3080 | 01:06:38 | 218 | 64.6743 (219) | 25.1356 / 65.0403 | `1cb2f3e8` | `62ba8c5d` |
| HW Bigram v3 WD | 4 | RTX 2080 Ti | 01:04:53 | 280 | 64.8193 (212) | 24.6926 / 65.0910 | `51a67a44` | `f9abb431` |
| `tva_original` WD | 0 | RTX 3080 | 01:11:09 | 203 | 79.5809 (233) | 35.5645 / 80.4406 | `f189a5ec` | `1bded868` |
| `tva_original` WD | 1 | RTX 3080 | 01:11:44 | 239 | 77.2739 (192) | 33.4740 / 77.9218 | `9b7deac4` | `90ec0e9c` |
| `tva_original` WD | 2 | RTX 3080 | 01:10:42 | 172 | 78.9908 (285) | 35.6918 / 79.1406 | `58678bda` | `c15feaf6` |
| `tva_original` WD | 3 | RTX 2080 Ti | 01:02:28 | 200 | 79.6292 (214) | 36.4594 / 80.2147 | `86ca59e8` | `e22df664` |
| `tva_original` WD | 4 | RTX 2080 Ti | 01:04:46 | 242 | 82.7493 (228) | 36.9360 / 83.3469 | `da855711` | `d7dd6a61` |
| HW Bigram v3 WI | 0 | RTX 2080 Ti | 01:08:12 | 278 | 43.7093 (263) | 16.2160 / 43.7594 | `558578c7` | `86b0310d` |
| HW Bigram v3 WI | 1 | RTX 2080 Ti | 01:05:13 | 296 | 49.4402 (270) | 19.4406 / 49.6438 | `338a34cd` | `48b71366` |
| HW Bigram v3 WI | 2 | RTX 3080 | 01:06:49 | 286 | 45.9735 (272) | 15.5479 / 46.2793 | `6f550a32` | `77e59f29` |
| HW Bigram v3 WI | 3 | RTX 3080 | 01:09:31 | 287 | 40.8730 (280) | 14.0077 / 41.1640 | `91c5ced6` | `dcd24454` |
| HW Bigram v3 WI | 4 | RTX 3080 | 01:07:32 | 279 | 47.2779 (289) | 18.8750 / 47.4833 | `8f8c8c7d` | `67b00a9f` |
| `tva_original` WI | 0 | RTX 3080 | 01:12:41 | 272 | 52.4812 (260) | 20.9449 / 52.9574 | `d7e16655` | `92459b53` |
| `tva_original` WI | 1 | RTX 3080 | 01:09:55 | 254 | 55.3944 (256) | 24.0793 / 56.0560 | `91d0f0b7` | `b84c77b5` |
| `tva_original` WI | 2 | RTX 3080 | 01:08:02 | 263 | 55.6830 (258) | 21.6306 / 56.7278 | `c893f6c3` | `895f0ac5` |
| `tva_original` WI | 3 | RTX 2080 Ti | 01:11:04 | 266 | 48.2804 (267) | 18.6186 / 49.0741 | `ff571779` | `08c60b31` |
| `tva_original` WI | 4 | RTX 3080 | 01:07:32 | 284 | 59.4761 (284) | 26.3431 / 59.9127 | `009c1dca` | `b1fe0d80` |

</details>

---
## 2026-10-17 — English ED character baseline: fresh WD/WI five-fold reruns completed

All ten fresh character-baseline rerun folds completed 300 consecutive epochs
(0–299). These results use only `character_wi_cv_rerun` and
`character_wd_cv_rerun` under `results/thesis/ed/`; the historical ED fold-0
runs and the OnHW experiments remain separate.

Launch configs: `configs/thesis/ed/character_wi_cv_rerun.yaml` and
`configs/thesis/ed/character_wd_cv_rerun.yaml`. Every saved fold config matches
its launch config after substituting the fold index. Protocol: BLConv-B +
BiLSTM-B, seven input channels, fixed ED alphabet (79 classes including blank),
batch 32, eight DataLoader workers, 300 epochs, 30 warmup epochs, learning rate
0.001, standard augmentation enabled, no concatenation, cache enabled, seed 42,
CUDA, and fresh initialization (`checkpoint: null`).

### Validation results at each fold's best-CER epoch

Both metrics in each row come from the same selected epoch, following
`evaluate.py:get_mean_std_cv`. Epochs are zero-based. Means give equal weight
to each fold; standard deviations use the population convention (`ddof=0`).

| Split | Fold | Run ID | Selected epoch | Train samples | Validation samples | CER (%) | WER (%) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| WI | 0 | `20261015232734` | 266 | 2025 | 525 | 13.70787542 | 42.73182957 |
| WI | 1 | `20261016003749` | 287 | 2025 | 525 | 15.50582751 | 45.19083969 |
| WI | 2 | `20261016025635` | 291 | 2050 | 500 | 10.87687716 | 40.18858308 |
| WI | 3 | `20261016131221` | 299 | 2050 | 500 | 9.72188516 | 35.87301587 |
| WI | 4 | `20261016141958` | 255 | 2050 | 500 | 16.04115070 | 46.04519774 |
| WD | 0 | `20261016152921` | 247 | 2047 | 503 | 15.84727787 | 55.40032241 |
| WD | 1 | `20261016164333` | 254 | 2039 | 511 | 15.57899784 | 52.47944181 |
| WD | 2 | `20261016175116` | 264 | 2036 | 514 | 15.74721818 | 53.21009243 |
| WD | 3 | `20261016185730` | 205 | 2019 | 531 | 16.74362308 | 56.37960478 |
| WD | 4 | `20261016200528` | 233 | 2059 | 491 | 16.04037039 | 55.55555556 |

| Split | CER mean ± SD (%) | WER mean ± SD (%) |
| --- | ---: | ---: |
| WI | **13.17072319 ± 2.49546838** | **42.00589319 ± 3.68514991** |
| WD | **15.99149747 ± 0.40465024** | **54.60500340 ± 1.49325687** |

Independent best-WER minima are a separate selection convention: their means
are 41.90490906% for WI and 54.27923472% for WD. They must not replace the
paired WER values in the table above without relabeling the comparison.

WI has lower five-fold error than WD in this character-baseline experiment.
WI CER varies more across folds (population SD 2.50 percentage points) than
WD CER (0.40 points). The OnHW paper scores concern a different dataset and
are not direct benchmarks for these English sentence-level results.

### WI fold-2 slowdown and recovery

On 2026-10-16 the user reported a stall near epoch 231. During inspection,
WSL commands timed out and Windows committed-memory usage reached 97%; memory
pressure was a suspected contributor, not a proven root cause. Training
recovered in the same process without a checkpoint restart. The epoch-232
training log records an elapsed 2:37:31, followed by roughly 9–10 second
epochs. The completed record now contains all epochs through 299; its selected
epoch is 291 (CER 10.87687716%, WER 40.18858308%). The interruption affected
elapsed runtime; no missing epoch or selected-prediction mismatch was found.

### Verification and evidence

For all ten runs, independently recalculated the selected CER/WER using
`jiwer` and matched saved metrics within 1e-12 fractional error rate. Verified
all 300 prediction sets have the expected sample count and stored labels
exactly match the ordered validation annotations for the corresponding fold.
Best-CER, best-WER, and latest checkpoint files are present for every fold.
Both source archives match their authenticated SHA-256 values. No training
was launched and original run files were not modified during this check.

Machine-readable summary:
`results/thesis/ed/ed_char_cv_rerun_summary_20261017.json`.
It includes all fold scores, selection epochs, independent WER minima, sample
counts, dataset hashes, and SHA-256 hashes for every saved config, metrics,
log, and complete prediction file.

Summary SHA-256: `49933bfe4584e3f0ca97566dd0771c014d38b88170bdb03d96b57a50b19907bf`.


## 2026-11-01 — Tokenizer construction frozen on TVA's trainers (D024, D025)

Every ED tokenizer is now built by TVA's own `.train()` in `tva/tokenizers.py`.
A handwriting tokenizer adds one input, `allowed_pairs`, the letter pairs that
may join inside a token; that list is the only place connectivity enters.
Recorded as D024 (construction) and D025 (bigram segmentation) in
`docs/DECISIONS.md`. Ablations change settings only, never this code.

### Code

- `tva/tokenizers.py`: `allowed_pairs` and `name` options for bigram, BPE and
  Unigram training (default: every pair, the original TVA behavior);
  `split_at_pairs()` cuts BPE/Unigram training text between two letters whose
  pair is not allowed; `BigramTokenizer(policy='greedy' | 'dp')` and a
  `<fold>.scores.json` file with each selected bigram's text count.
- `tva/handwriting_tokenizers.py`: `connected_pairs()` ranks letter pairs by
  `exact_alignment_connected_rate` (at least 20 aligned observations, ties
  alphabetical). The handwriting bigram allows the k most connected pairs for
  k bigram slots and stores their connected rates as scores; handwriting BPE
  and Unigram allow the 145 most connected pairs (rate at least 0.5).
  `LegacyBigramTokenizer` loads earlier files with embedded utilities.
- Removed: `tva/handwriting/training.py`, `UnigramEMTokenizer`, its test file
  and the `unigram_trainer/` configs. `tokenizers==0.23.1` pinned in
  `requirements.txt` (already in `environment.yml`).
- The compression-matched controls are now TVA's letters-only tokenizer
  trained with 79 + k classes for every k = 1..145; the drawn bigrams are TVA's
  bigram with the drawn pairs as allowed pairs.

### Frozen artifacts (IAM only, no ED labels read)

| Directory | Classes | IAM characters per token | Notes |
| --- | ---: | ---: | --- |
| `ed/handwriting/bigram_v3` | 224 | 1.3353 | Same 145 pairs as `ed/handwriting/bigram`; IDs now in TVA frequency order |
| `ed/handwriting/bpe_v3` | 224 | 1.4097 | 102 of 145 pieces shared with the previous handwriting BPE, 71 with TVA's |
| `ed/handwriting/unigram_v3` | 224 | 1.2842 | 59 shared with the previous handwriting Unigram, 39 with TVA's |
| `ed/linguistic/bigram_matched` | 141 | 1.3360 | k = 62; `0.json` unchanged, `selection.json` rewritten in the new schema |
| `ed/linguistic/bpe_matched_v3` | 150 | 1.4089 | k = 71 |
| `ed/linguistic/unigram_matched_v3` | 115 | 1.2862 | k = 36 |
| `ed/linguistic/bigram_drawn/draw{0,1,2}` | 224 | 1.3355, 1.3348, 1.3346 | Same seeds, α and bigrams as on 2026-10-31; IDs now in TVA order |

`linguistic/bigram` and `linguistic/bigram_letters` were retrained with
`PYTHONHASHSEED=42`; their `0.json` files are byte-identical and they gained
`<fold>.scores.json`. Every handwriting BPE/Unigram piece joins only allowed
pairs; 50% of TVA's BPE pieces and 61% of its Unigram pieces join a pair that
is usually written apart. Hugging Face's Unigram trainer is not
bit-reproducible, even run to run (scores differ by about 1e-15, which can
reorder IDs), so Unigram files are frozen once and checked by their pieces.

Files from before D024 stay at their paths, so the saved configs of completed
runs still decode correctly.

### Configs and runs

The handwriting configs now use the keys `bigram`, `bpe` and `unigram` with the
`*_v3` directories, so each differs from its linguistic partner only in
`dir_tokenizer` and `dir_work`. Results go to
`results/thesis/ed/handwriting_{bigram,bpe,unigram}_v3_{wd,wi}` and
`linguistic_{bpe,unigram}_matched_v3_{wd,wi}`. Required fold-0 runs: the six
handwriting configs and the two still missing linguistic Unigram configs
(`subword_comparison/unigram_linguistic_{wd,wi}.yaml`); then the BPE/Unigram
compression-matched and drawn controls. Earlier handwriting results
(`handwriting_{wd,wi}`, `handwriting_{bpe,unigram}_v2_*`) are reported as the
previous method; `tva/ed_analysis.py` lists them as `*_previous`.

### Validation

The full test suite passes (76 passed, 3 skipped for local ED/OnHW data), with
and without `PYTHONHASHSEED=42`. Tests check that every frozen file is
reproduced by the code (bytes, or pieces for Unigram), that allowing every pair
reproduces TVA's BPE byte for byte, that the `dp` policy on `bigram_v3` gives
the same tokens as the previous utility-based handwriting bigram on all IAM
lines, and that every config differs from its partner only in tokenizer
directory and output. No recognition training was run.

## 2026-11-01 — ED fold-0 compression-matched recognition results

Historical results for the pre-D024 tokenizer method, retained after the
2026-11-01 construction freeze. The BPE/Unigram config paths below now point
to v3 artifacts; the linked saved run files identify the artifacts evaluated
here. These results do not evaluate the new v3 method.

Recorded all six user-supplied compression-matched WD/WI results. Every
reported `best` value and its epoch matches the local saved metric file
exactly; every run contains epochs 0–299. Configured settings are fold 0,
seed 42, batch size 32, 300 epochs, and the extracted ED data. These results
are a separate comparison from the equal-145-piece conditions above. No
recognition or tokenizer training was launched to record this entry.

### Compression matching and vocabulary sizes

The number of pieces was selected using IAM training text only, without ED
labels or recognition scores. These are approximate IAM compression matches,
not a guarantee of identical compression on ED. The Unigram control retrains
the text-only EM for each budget; it is not a prefix of a learned vocabulary.

| Control | Learned pieces | Output classes | IAM chars/token: linguistic control | IAM chars/token: handwriting partner |
| --- | ---: | ---: | ---: | ---: |
| Bigram | 62 | 141 | 1.336026 | 1.335293 |
| Bpe | 59 | 138 | 1.378576 | 1.379326 |
| Unigram | 55 | 134 | 1.367267 | 1.364615 |

The handwriting partners all have 145 learned pieces and 224 output classes.
The 79 base classes are the 78 ED characters plus the CTC blank. Selection
records: [bigram](../../artifacts/tokenizers/ed/linguistic/bigram_matched/selection.json),
[BPE](../../artifacts/tokenizers/ed/linguistic/bpe_matched/selection.json), and
[Unigram](../../artifacts/tokenizers/ed/linguistic/unigram_matched/selection.json).

### Commands and saved runs

Run commands use `python main.py -c <config>`, from the repository root.
Metric links below include each configured output directory and fold.

| Condition | Config | Saved metrics |
| --- | --- | --- |
| `bigram_linguistic_matched_wd` | [compression_matched/bigram_linguistic_matched_wd.yaml](../../configs/thesis/ed/compression_matched/bigram_linguistic_matched_wd.yaml) | [train_20261031163351.json](../../results/thesis/ed/linguistic_bigram_matched_v2_wd/0/train_20261031163351.json) |
| `bigram_linguistic_matched_wi` | [compression_matched/bigram_linguistic_matched_wi.yaml](../../configs/thesis/ed/compression_matched/bigram_linguistic_matched_wi.yaml) | [train_20261031224705.json](../../results/thesis/ed/linguistic_bigram_matched_v2_wi/0/train_20261031224705.json) |
| `bpe_linguistic_matched_wd` | [compression_matched/bpe_linguistic_matched_wd.yaml](../../configs/thesis/ed/compression_matched/bpe_linguistic_matched_wd.yaml) | [train_20261101001738.json](../../results/thesis/ed/linguistic_bpe_matched_v2_wd/0/train_20261101001738.json) |
| `bpe_linguistic_matched_wi` | [compression_matched/bpe_linguistic_matched_wi.yaml](../../configs/thesis/ed/compression_matched/bpe_linguistic_matched_wi.yaml) | [train_20261101123121.json](../../results/thesis/ed/linguistic_bpe_matched_v2_wi/0/train_20261101123121.json) |
| `unigram_linguistic_matched_wd` | [compression_matched/unigram_linguistic_matched_wd.yaml](../../configs/thesis/ed/compression_matched/unigram_linguistic_matched_wd.yaml) | [train_20261101135333.json](../../results/thesis/ed/linguistic_unigram_matched_wd/0/train_20261101135333.json) |
| `unigram_linguistic_matched_wi` | [compression_matched/unigram_linguistic_matched_wi.yaml](../../configs/thesis/ed/compression_matched/unigram_linguistic_matched_wi.yaml) | [train_20261101151209.json](../../results/thesis/ed/linguistic_unigram_matched_wi/0/train_20261101151209.json) |

### Exact reported minima

CER and WER are fractions; epochs are zero-based. Each metric is its own
validation minimum, so the reported CER and WER may correspond to different
checkpoints. Levenshtein distance is mean edit distance. Average sentence
length is `[0, 42.17693836978131]` for all WD runs and
`[0, 41.76952380952381]` for all WI runs.

| Condition | CER `[epoch, value]` | WER `[epoch, value]` | Levenshtein distance `[epoch, value]` |
| --- | --- | --- | --- |
| `bigram_linguistic_matched_wd` | `[165, 0.22884751355173227]` | `[190, 0.6329930145083289]` | `[165, 9.652087475149106]` |
| `bigram_linguistic_matched_wi` | `[276, 0.17173605727575356]` | `[277, 0.4606516290726817]` | `[276, 7.173333333333333]` |
| `bpe_linguistic_matched_wd` | `[234, 0.22620787178882865]` | `[234, 0.614185921547555]` | `[234, 9.540755467196819]` |
| `bpe_linguistic_matched_wi` | `[253, 0.15522823658169546]` | `[253, 0.4380952380952381]` | `[253, 6.483809523809524]` |
| `unigram_linguistic_matched_wd` | `[123, 0.23002592505302852]` | `[221, 0.6327243417517464]` | `[123, 9.701789264413518]` |
| `unigram_linguistic_matched_wi` | `[294, 0.16339094349947558]` | `[272, 0.43583959899749375]` | `[294, 6.826666666666667]` |

### Comparison with handwriting partners

All values below are percentages; lower is better. Handwriting BPE and
Unigram use the updated `_v2` runs, while handwriting bigram reuses the
unchanged earlier fold-0 runs. Metric minima are independently selected on
both sides, following the convention used throughout these entries.

| Tokenizer | Setting | Matched linguistic CER (%) | Handwriting CER (%) | Matched linguistic WER (%) | Handwriting WER (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| Bigram | WD | 22.8848 | 24.2706 | 63.2993 | 64.8039 |
| Bigram | WI | 17.1736 | 16.4212 | 46.0652 | 44.8371 |
| Bpe | WD | 22.6208 | 24.8881 | 61.4186 | 64.4546 |
| Bpe | WI | 15.5228 | 16.7039 | 43.8095 | 44.4110 |
| Unigram | WD | 23.0026 | 24.2517 | 63.2724 | 63.5948 |
| Unigram | WI | 16.3391 | 16.7130 | 43.5840 | 45.2130 |

Handwriting metric sources:

- Bigram: [WD](../../results/thesis/ed/handwriting_wd/0/train_20260923234401.json), [WI](../../results/thesis/ed/handwriting_wi/0/train_20260924144953.json).
- Bpe: [WD](../../results/thesis/ed/handwriting_bpe_v2_wd/0/train_20261026120710.json), [WI](../../results/thesis/ed/handwriting_bpe_v2_wi/0/train_20261026131408.json).
- Unigram: [WD](../../results/thesis/ed/handwriting_unigram_v2_wd/0/train_20261026152016.json), [WI](../../results/thesis/ed/handwriting_unigram_v2_wi/0/train_20261026163746.json).

The matched linguistic controls have lower CER and WER in five of six
comparisons (all three WD pairs, BPE WI and Unigram WI). Handwriting bigram
retains lower CER and WER in WI. In particular, the previously observed
handwriting advantages over equal-size text-only BPE/Unigram do not persist
against these smaller, approximately compression-matched controls on fold 0.

This supports the practical finding that smaller text-only vocabularies can
match or outperform the 145-piece handwriting vocabularies in most of these
conditions. It does not establish that compression alone causes the result:
the controls also change output-class count, token frequencies, and vocabulary
composition. Compression was matched approximately on IAM, not exactly on ED.
These are single-fold, single-seed validation minima, without a statistical
equivalence or significance assessment; the WI bigram exception also prevents
a blanket conclusion that connectivity has no benefit.

All six compression-matched fold-0 conditions now have supplied and verified
results. This completes the compression-matched block, not a five-fold study.
The two standard TVA/Hugging Face linguistic Unigram conditions previously
listed as outstanding are separate from this text-only EM control.

## 2026-11-01 — Standard linguistic Unigram WD/WI fold 0 completed

Both previously missing standard linguistic Unigram runs completed all 300
epochs (0–299). Saved configs exactly match the corresponding
`subword_comparison/unigram_linguistic_{wd,wi}.yaml` templates: fold 0,
seed 42, batch size 32, 300 epochs, and extracted ED data. The frozen IAM
linguistic Unigram has 224 output classes and uses TVA/Hugging Face Unigram
with letters-only training. These runs are not the retired text-only Unigram
EM condition and do not use the handwriting vocabulary.

### Primary results: both metrics at the best-CER epoch

CER and WER below are percentages from the same selected epoch. The current
results overview above has been updated with these values; handwriting `v3`
cells remain empty until those runs are complete.

| Setting | Selected epoch | CER (%) | WER (%) | Mean Levenshtein distance | Average sentence length |
| --- | ---: | ---: | ---: | ---: | ---: |
| WD | 166 | [29.5310](../../results/thesis/ed/linguistic_unigram_v2_wd/0/train_20261101184618.json) | 69.5594 | 12.455268389662027 | 42.17693836978131 |
| WI | 276 | [18.4140](../../results/thesis/ed/linguistic_unigram_v2_wi/0/train_20261101200726.json) | 45.5890 | 7.691428571428571 | 41.76952380952381 |

### Commands and saved evidence

Commands are `python main.py -c <config>` from the repository root.

| Setting | Launch config | Saved config | Saved metrics |
| --- | --- | --- | --- |
| WD | [unigram_linguistic_wd.yaml](../../configs/thesis/ed/subword_comparison/unigram_linguistic_wd.yaml) | [train_20261101184618.yaml](../../results/thesis/ed/linguistic_unigram_v2_wd/0/train_20261101184618.yaml) | [train_20261101184618.json](../../results/thesis/ed/linguistic_unigram_v2_wd/0/train_20261101184618.json) |
| WI | [unigram_linguistic_wi.yaml](../../configs/thesis/ed/subword_comparison/unigram_linguistic_wi.yaml) | [train_20261101200726.yaml](../../results/thesis/ed/linguistic_unigram_v2_wi/0/train_20261101200726.yaml) | [train_20261101200726.json](../../results/thesis/ed/linguistic_unigram_v2_wi/0/train_20261101200726.json) |

### Exact independent minima (secondary record)

These are the saved `best` dictionaries, retained for comparison with older
entries. They are not the checkpoint convention used in the overview. In WD,
best WER is 68.1891% at epoch 214, while WER at the minimum-CER epoch 166 is
69.5594%. In WI, both minima occur at epoch 276.

**WD:**

```json
{
  "levenshtein_distance": [
    166,
    12.455268389662027
  ],
  "average_sentence_length": [
    0,
    42.17693836978131
  ],
  "character_error_rate": [
    166,
    0.2953099222248409
  ],
  "word_error_rate": [
    214,
    0.6818914562063407
  ]
}
```

**WI:**

```json
{
  "levenshtein_distance": [
    276,
    7.691428571428571
  ],
  "average_sentence_length": [
    0,
    41.76952380952381
  ],
  "character_error_rate": [
    276,
    0.18413972365360937
  ],
  "word_error_rate": [
    276,
    0.45588972431077696
  ]
}
```

### Reproducibility identifiers

**WD:**

- [train_20261101184618.json](../../results/thesis/ed/linguistic_unigram_v2_wd/0/train_20261101184618.json): SHA-256 `4322e5dc6848bc353acac7314c465c36f5199b1e88d054f26d64d3c1cdbc0b02`.
- [train_20261101184618.yaml](../../results/thesis/ed/linguistic_unigram_v2_wd/0/train_20261101184618.yaml): SHA-256 `98eafa9c241dc05c8da92415d1935f6961146782da4b2b90ac8eb960eb217ba0`.
- [0.json](../../artifacts/tokenizers/ed/linguistic/unigram/0.json): SHA-256 `3f2b8cc923f100eec2bf6d3d1d882e8120e8607a2eb579a12069cc49d526c75c`.

**WI:**

- [train_20261101200726.json](../../results/thesis/ed/linguistic_unigram_v2_wi/0/train_20261101200726.json): SHA-256 `345e29453c7ace3563b6fecf982ad4dfa5648be2cfb064e919b7952c274a07c0`.
- [train_20261101200726.yaml](../../results/thesis/ed/linguistic_unigram_v2_wi/0/train_20261101200726.yaml): SHA-256 `324a73e56ef0ca3fa4433cd11b9b69a9efcd80d2de6c83065f7b9dcdb8af7f85`.
- [0.json](../../artifacts/tokenizers/ed/linguistic/unigram/0.json): SHA-256 `3f2b8cc923f100eec2bf6d3d1d882e8120e8607a2eb579a12069cc49d526c75c`.

The old outstanding-result notes above describe their recording date and are
now superseded by this completion entry. All three linguistic tokenizer
families now have fold-0 WD/WI results, including the letters-only bigram
partner. No new handwriting scores were inferred from previous versions, and
no training was launched while recording these results.

## 2026-11-02 — Handwriting v3 Bigram, BPE and Unigram fold 0 completed

All six handwriting `v3` runs completed epochs 0–299. Saved configs exactly
match the current `subword_comparison/{bigram,bpe,unigram}_handwriting_{wd,wi}`
launch templates: seed 42, batch size 32, 300 epochs, the extracted ED data,
and the frozen `artifacts/tokenizers/ed/handwriting/{bigram,bpe,unigram}_v3`
files. Each tokenizer has 145 learned pieces and 224 output classes. Bigram
uses greedy segmentation. Training logs record epoch 299 and final summaries.

### Primary scores: CER and WER from the best-CER epoch

These are percentages from the same epoch, selected by minimum validation
CER with the earliest epoch breaking a tie. The handwriting columns in all
current-results tables above now use these scores. Earlier handwriting
results remain separate historical conditions.

| Tokenizer | Setting | Selected epoch | CER (%) | WER (%) | Mean Levenshtein distance |
| --- | --- | ---: | ---: | ---: | ---: |
| Bigram | WD | 273 | [26.0665](../../results/thesis/ed/handwriting_bigram_v3_wd/0/train_20261102000404.json) | 66.8726 | 10.99403578528827 |
| Bigram | WI | 277 | [16.8772](../../results/thesis/ed/handwriting_bigram_v3_wi/0/train_20261102011808.json) | 45.7644 | 7.0495238095238095 |
| BPE | WD | 188 | [25.4160](../../results/thesis/ed/handwriting_bpe_v3_wd/0/train_20261102023305.json) | 65.0457 | 10.719681908548708 |
| BPE | WI | 273 | [16.7632](../../results/thesis/ed/handwriting_bpe_v3_wi/0/train_20261102034657.json) | 44.1604 | 7.001904761904762 |
| Unigram | WD | 142 | [23.8699](../../results/thesis/ed/handwriting_unigram_v3_wd/0/train_20261102050157.json) | 65.1531 | 10.067594433399602 |
| Unigram | WI | 284 | [15.3313](../../results/thesis/ed/handwriting_unigram_v3_wi/0/train_20261102061619.json) | 43.0576 | 6.403809523809524 |

Average sentence length is 42.17693836978131 for WD and 41.76952380952381
for WI. These are fold-0, single-seed results, not five-fold averages.

### Commands and saved evidence

Commands use `python main.py -c <config>` from the repository root.

| Tokenizer | Setting | Launch config | Saved config | Saved metrics |
| --- | --- | --- | --- | --- |
| Bigram | WD | [bigram_handwriting_wd.yaml](../../configs/thesis/ed/subword_comparison/bigram_handwriting_wd.yaml) | [train_20261102000404.yaml](../../results/thesis/ed/handwriting_bigram_v3_wd/0/train_20261102000404.yaml) | [train_20261102000404.json](../../results/thesis/ed/handwriting_bigram_v3_wd/0/train_20261102000404.json) |
| Bigram | WI | [bigram_handwriting_wi.yaml](../../configs/thesis/ed/subword_comparison/bigram_handwriting_wi.yaml) | [train_20261102011808.yaml](../../results/thesis/ed/handwriting_bigram_v3_wi/0/train_20261102011808.yaml) | [train_20261102011808.json](../../results/thesis/ed/handwriting_bigram_v3_wi/0/train_20261102011808.json) |
| BPE | WD | [bpe_handwriting_wd.yaml](../../configs/thesis/ed/subword_comparison/bpe_handwriting_wd.yaml) | [train_20261102023305.yaml](../../results/thesis/ed/handwriting_bpe_v3_wd/0/train_20261102023305.yaml) | [train_20261102023305.json](../../results/thesis/ed/handwriting_bpe_v3_wd/0/train_20261102023305.json) |
| BPE | WI | [bpe_handwriting_wi.yaml](../../configs/thesis/ed/subword_comparison/bpe_handwriting_wi.yaml) | [train_20261102034657.yaml](../../results/thesis/ed/handwriting_bpe_v3_wi/0/train_20261102034657.yaml) | [train_20261102034657.json](../../results/thesis/ed/handwriting_bpe_v3_wi/0/train_20261102034657.json) |
| Unigram | WD | [unigram_handwriting_wd.yaml](../../configs/thesis/ed/subword_comparison/unigram_handwriting_wd.yaml) | [train_20261102050157.yaml](../../results/thesis/ed/handwriting_unigram_v3_wd/0/train_20261102050157.yaml) | [train_20261102050157.json](../../results/thesis/ed/handwriting_unigram_v3_wd/0/train_20261102050157.json) |
| Unigram | WI | [unigram_handwriting_wi.yaml](../../configs/thesis/ed/subword_comparison/unigram_handwriting_wi.yaml) | [train_20261102061619.yaml](../../results/thesis/ed/handwriting_unigram_v3_wi/0/train_20261102061619.yaml) | [train_20261102061619.json](../../results/thesis/ed/handwriting_unigram_v3_wi/0/train_20261102061619.json) |

### Exact independent minima (secondary record)

The saved `best` summaries below preserve the independent minima. They
do not define the WER used in the primary tables unless its epoch also
matches the best-CER epoch.

| Tokenizer | Setting | CER `[epoch, fraction]` | WER `[epoch, fraction]` | Levenshtein distance `[epoch, value]` |
| --- | --- | --- | --- | --- |
| Bigram | WD | `[273, 0.2606646240867311]` | `[271, 0.6644277270284793]` | `[273, 10.99403578528827]` |
| Bigram | WI | `[277, 0.16877194582516303]` | `[277, 0.45764411027568924]` | `[277, 7.0495238095238095]` |
| BPE | WD | `[188, 0.2541597925995758]` | `[188, 0.6504567436861902]` | `[188, 10.719681908548708]` |
| BPE | WI | `[273, 0.16763190295955127]` | `[274, 0.4388471177944862]` | `[273, 7.001904761904762]` |
| Unigram | WD | `[142, 0.23869903370256892]` | `[233, 0.6477700161203654]` | `[142, 10.067594433399602]` |
| Unigram | WI | `[284, 0.15331296456746774]` | `[267, 0.42781954887218043]` | `[284, 6.403809523809524]` |

For every WD run, the saved average-sentence-length minimum is
`[0, 42.17693836978131]`; for every WI run it is `[0, 41.76952380952381]`.

### Reproducibility identifiers

**Bigram WD:**

- [train_20261102000404.json](../../results/thesis/ed/handwriting_bigram_v3_wd/0/train_20261102000404.json): SHA-256 `621a1c149ff3f56e23f414cd709f39bc2bb38fe6d316f0ff97da2c97fd814e33`.
- [train_20261102000404.yaml](../../results/thesis/ed/handwriting_bigram_v3_wd/0/train_20261102000404.yaml): SHA-256 `81f5aa14f62f363f23bc8c54471626749aec2ca5de0649f1a990f9879a8ae528`.
- [0.json](../../artifacts/tokenizers/ed/handwriting/bigram_v3/0.json): SHA-256 `d95208440c44505beaada1f29aee253fd8348bc8c77c16fd1b21d90b8e7743a7`.
- [0.scores.json](../../artifacts/tokenizers/ed/handwriting/bigram_v3/0.scores.json): SHA-256 `83b45f93c396febf9f00532b6729469e560d3523a8a82942e27e18104b8fff15`.

**Bigram WI:**

- [train_20261102011808.json](../../results/thesis/ed/handwriting_bigram_v3_wi/0/train_20261102011808.json): SHA-256 `f3b291ca8efc7413bdbf20bf95b52874cda713a00d34ed55d1d55ac1e4326e2a`.
- [train_20261102011808.yaml](../../results/thesis/ed/handwriting_bigram_v3_wi/0/train_20261102011808.yaml): SHA-256 `5facbfb8216c34aea6bf99d1fac32029ae975804feaf2e58c4b6567d7f104d29`.
- [0.json](../../artifacts/tokenizers/ed/handwriting/bigram_v3/0.json): SHA-256 `d95208440c44505beaada1f29aee253fd8348bc8c77c16fd1b21d90b8e7743a7`.
- [0.scores.json](../../artifacts/tokenizers/ed/handwriting/bigram_v3/0.scores.json): SHA-256 `83b45f93c396febf9f00532b6729469e560d3523a8a82942e27e18104b8fff15`.

**BPE WD:**

- [train_20261102023305.json](../../results/thesis/ed/handwriting_bpe_v3_wd/0/train_20261102023305.json): SHA-256 `75ddeed36d2bd4d64f1a01fcc15fe18bfa8a533fc9884ae55f1d0fdf8fee7f35`.
- [train_20261102023305.yaml](../../results/thesis/ed/handwriting_bpe_v3_wd/0/train_20261102023305.yaml): SHA-256 `f785554c02a0fbb9453f017b0c66afb03e48e50d6e74e6991e66914a66e65086`.
- [0.json](../../artifacts/tokenizers/ed/handwriting/bpe_v3/0.json): SHA-256 `c20e029e3ab8d8be7f67e58aa8816a3c2930ade9ef6356dfe4d65bd68bf1f3fc`.

**BPE WI:**

- [train_20261102034657.json](../../results/thesis/ed/handwriting_bpe_v3_wi/0/train_20261102034657.json): SHA-256 `c3bfe440ad641db563fac21e2dee954c396ceaa3a4aeded892d5b0afe5235511`.
- [train_20261102034657.yaml](../../results/thesis/ed/handwriting_bpe_v3_wi/0/train_20261102034657.yaml): SHA-256 `c35e368eba737088ac29e417feaafb87421964798e254a12b95b8cfed6aaa8c6`.
- [0.json](../../artifacts/tokenizers/ed/handwriting/bpe_v3/0.json): SHA-256 `c20e029e3ab8d8be7f67e58aa8816a3c2930ade9ef6356dfe4d65bd68bf1f3fc`.

**Unigram WD:**

- [train_20261102050157.json](../../results/thesis/ed/handwriting_unigram_v3_wd/0/train_20261102050157.json): SHA-256 `516f8d3dcb64c96254718ae2310e2e0c4d1cfd3977031a6413e1fd8c7bad6d53`.
- [train_20261102050157.yaml](../../results/thesis/ed/handwriting_unigram_v3_wd/0/train_20261102050157.yaml): SHA-256 `c193e511a2f38f53b8b2786fbf5e49f158a8f30f004d31fe78bd7ff1f6a6eceb`.
- [0.json](../../artifacts/tokenizers/ed/handwriting/unigram_v3/0.json): SHA-256 `e9887467132cf55674b1145213a5d66de51c23b5ca61099bb1cc1419525a6e5d`.

**Unigram WI:**

- [train_20261102061619.json](../../results/thesis/ed/handwriting_unigram_v3_wi/0/train_20261102061619.json): SHA-256 `9d24835f58a1644926a4a02f69ccf119c82768074f640046497e936b9d5996b1`.
- [train_20261102061619.yaml](../../results/thesis/ed/handwriting_unigram_v3_wi/0/train_20261102061619.yaml): SHA-256 `bff91ec5e6d7cc9aee31c9e77859b07f616e4a65e22a83a1ef6d46d62c4f76ee`.
- [0.json](../../artifacts/tokenizers/ed/handwriting/unigram_v3/0.json): SHA-256 `e9887467132cf55674b1145213a5d66de51c23b5ca61099bb1cc1419525a6e5d`.

### Interpretation and remaining runs

Against the primary letters-only linguistic bigram and the standard
linguistic BPE/Unigram, handwriting has lower CER in all six comparisons.
WER at the selected epoch is lower in five comparisons; BPE WI is the
exception (handwriting 44.1604% versus linguistic 43.5338%). The CER gains
are larger in WD than WI for all three families. Character recognition still
has lower fold-0 CER than all these subword conditions.

The existing 62-piece compression-matched linguistic bigram has lower WD CER
than handwriting bigram, while handwriting bigram has lower WI CER. The new
71-piece BPE and 36-piece Unigram compression-matched runs are still pending,
as are the three size-and-compression-matched bigram draws under WD/WI.
These controls and further folds are needed before attributing differences
to connectivity or making a claim about a greater WI benefit.

Also corrected a progress-log transcription typo: the completed linguistic
Unigram WD CER is **29.5310%** (raw fraction `0.2953099222248409`), matching
the existing experiment table, rather than 29.5318%. Earlier result values
and saved run files were not changed. No training was launched for this update.

## 2026-11-02 — Compression-matched v3 BPE and Unigram fold 0 completed

All four BPE/Unigram compression-matched `v3` runs completed epochs 0–299.
Saved configs exactly match the current
`compression_matched/{bpe,unigram}_linguistic_matched_{wd,wi}.yaml` launch
templates: fold 0, seed 42, batch size 32, 300 epochs, and extracted ED data.
BPE uses 71 learned pieces and 150 classes; Unigram uses 36 learned pieces
and 115 classes. These are the frozen TVA-trained controls for the handwriting
`v3` tokenizers, separately from the earlier 59-merge BPE and 55-piece EM
Unigram conditions. Training logs record epoch 299 and final summaries.

### Primary scores: both metrics at the best-CER epoch

CER and WER below are percentages from the same epoch, selected by minimum
validation CER (earliest epoch for a tie). The current compression-matched
overview now contains all six WD/WI conditions, including the retained
62-piece bigram control.

| Tokenizer | Setting | Selected epoch | CER (%) | WER (%) | Mean Levenshtein distance |
| --- | --- | ---: | ---: | ---: | ---: |
| BPE | WD | 161 | [24.3884](../../results/thesis/ed/linguistic_bpe_matched_v3_wd/0/train_20261102151215.json) | 64.6964 | 10.286282306163022 |
| BPE | WI | 276 | [16.5990](../../results/thesis/ed/linguistic_bpe_matched_v3_wi/0/train_20261102162636.json) | 44.7619 | 6.933333333333334 |
| Unigram | WD | 265 | [21.0747](../../results/thesis/ed/linguistic_unigram_matched_v3_wd/0/train_20261102174155.json) | 61.2305 | 8.888667992047713 |
| Unigram | WI | 242 | [15.6870](../../results/thesis/ed/linguistic_unigram_matched_v3_wi/0/train_20261102185535.json) | 44.1103 | 6.552380952380952 |

Average sentence length is 42.17693836978131 for WD and 41.76952380952381
for WI. These are fold-0, single-seed results, not five-fold averages.

### Commands and saved evidence

Commands use `python main.py -c <config>` from the repository root.

| Tokenizer | Setting | Launch config | Saved config | Saved metrics |
| --- | --- | --- | --- | --- |
| BPE | WD | [bpe_linguistic_matched_wd.yaml](../../configs/thesis/ed/compression_matched/bpe_linguistic_matched_wd.yaml) | [train_20261102151215.yaml](../../results/thesis/ed/linguistic_bpe_matched_v3_wd/0/train_20261102151215.yaml) | [train_20261102151215.json](../../results/thesis/ed/linguistic_bpe_matched_v3_wd/0/train_20261102151215.json) |
| BPE | WI | [bpe_linguistic_matched_wi.yaml](../../configs/thesis/ed/compression_matched/bpe_linguistic_matched_wi.yaml) | [train_20261102162636.yaml](../../results/thesis/ed/linguistic_bpe_matched_v3_wi/0/train_20261102162636.yaml) | [train_20261102162636.json](../../results/thesis/ed/linguistic_bpe_matched_v3_wi/0/train_20261102162636.json) |
| Unigram | WD | [unigram_linguistic_matched_wd.yaml](../../configs/thesis/ed/compression_matched/unigram_linguistic_matched_wd.yaml) | [train_20261102174155.yaml](../../results/thesis/ed/linguistic_unigram_matched_v3_wd/0/train_20261102174155.yaml) | [train_20261102174155.json](../../results/thesis/ed/linguistic_unigram_matched_v3_wd/0/train_20261102174155.json) |
| Unigram | WI | [unigram_linguistic_matched_wi.yaml](../../configs/thesis/ed/compression_matched/unigram_linguistic_matched_wi.yaml) | [train_20261102185535.yaml](../../results/thesis/ed/linguistic_unigram_matched_v3_wi/0/train_20261102185535.yaml) | [train_20261102185535.json](../../results/thesis/ed/linguistic_unigram_matched_v3_wi/0/train_20261102185535.json) |

### Exact independent minima (secondary record)

These are the saved `best` values. Independently minimum WER is not substituted
for WER at the selected best-CER epoch in the primary tables.

| Tokenizer | Setting | CER `[epoch, fraction]` | WER `[epoch, fraction]` | Levenshtein distance `[epoch, value]` |
| --- | --- | --- | --- | --- |
| BPE | WD | `[161, 0.24388404430827246]` | `[195, 0.6432025792584632]` | `[161, 10.286282306163022]` |
| BPE | WI | `[276, 0.16599024123307035]` | `[276, 0.44761904761904764]` | `[276, 6.933333333333334]` |
| Unigram | WD | `[265, 0.21074711289182183]` | `[222, 0.609081139172488]` | `[265, 8.888667992047713]` |
| Unigram | WI | `[242, 0.15686989830817638]` | `[277, 0.4370927318295739]` | `[242, 6.552380952380952]` |

The saved average-sentence-length minima are `[0, 42.17693836978131]` for
WD and `[0, 41.76952380952381]` for WI.

### Comparison with the handwriting v3 partners

Both metrics on each side come from that run's own best-CER epoch. All values
are percentages.

| Tokenizer | Setting | Matched linguistic CER (%) | Handwriting CER (%) | Matched linguistic WER (%) | Handwriting WER (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| BPE | WD | 24.3884 | [25.4160](../../results/thesis/ed/handwriting_bpe_v3_wd/0/train_20261102023305.json) | 64.6964 | 65.0457 |
| BPE | WI | 16.5990 | [16.7632](../../results/thesis/ed/handwriting_bpe_v3_wi/0/train_20261102034657.json) | 44.7619 | 44.1604 |
| Unigram | WD | 21.0747 | [23.8699](../../results/thesis/ed/handwriting_unigram_v3_wd/0/train_20261102050157.json) | 61.2305 | 65.1531 |
| Unigram | WI | 15.6870 | [15.3313](../../results/thesis/ed/handwriting_unigram_v3_wi/0/train_20261102061619.json) | 44.1103 | 43.0576 |

Across all six compression-matched comparisons in the current overview,
linguistic controls have lower CER in four cases (all three WD pairs and
BPE WI); handwriting has lower CER for bigram WI and Unigram WI. WER at
best-CER is lower for the linguistic controls in all three WD pairs and
for handwriting in all three WI pairs. BPE WI therefore trades a small
linguistic CER advantage for a handwriting WER advantage.

These results do not show a consistent handwriting advantage at approximate
compression matching. They also do not isolate compression or demonstrate
equivalence: the linguistic controls have fewer output classes, compression
was matched approximately on IAM rather than exactly on ED, and only one
fold and seed are represented. The size-and-compression-matched bigram draws
and additional folds remain necessary controls before stronger conclusions.

### Reproducibility identifiers

**BPE WD:**

- [train_20261102151215.json](../../results/thesis/ed/linguistic_bpe_matched_v3_wd/0/train_20261102151215.json): SHA-256 `f885578cbdab9b32adc43783339c47a91190465e2cfeaad527ccdda9487f3957`.
- [train_20261102151215.yaml](../../results/thesis/ed/linguistic_bpe_matched_v3_wd/0/train_20261102151215.yaml): SHA-256 `d2fc0b61f105fe030980e9bac5a1792c8bf612ca588bc06145b74cf55c77eba5`.
- [0.json](../../artifacts/tokenizers/ed/linguistic/bpe_matched_v3/0.json): SHA-256 `6871bda898d841db36d811a8312c75fbf25e8c7518c5dc12a6da0e5a217169a1`.
- [selection.json](../../artifacts/tokenizers/ed/linguistic/bpe_matched_v3/selection.json): SHA-256 `654040b66702580464a8422ce016e18280587341d5839f7c037d7358ccdc0d52`.

**BPE WI:**

- [train_20261102162636.json](../../results/thesis/ed/linguistic_bpe_matched_v3_wi/0/train_20261102162636.json): SHA-256 `2ca5446fb4938b0bc54d1ade87c8fc7f0439737a6f270a3af1411fb33b219a4d`.
- [train_20261102162636.yaml](../../results/thesis/ed/linguistic_bpe_matched_v3_wi/0/train_20261102162636.yaml): SHA-256 `50409e32c6bd665733410ddc9c30aa807cf9e58d814e8b3a73699fded9578517`.
- [0.json](../../artifacts/tokenizers/ed/linguistic/bpe_matched_v3/0.json): SHA-256 `6871bda898d841db36d811a8312c75fbf25e8c7518c5dc12a6da0e5a217169a1`.
- [selection.json](../../artifacts/tokenizers/ed/linguistic/bpe_matched_v3/selection.json): SHA-256 `654040b66702580464a8422ce016e18280587341d5839f7c037d7358ccdc0d52`.

**Unigram WD:**

- [train_20261102174155.json](../../results/thesis/ed/linguistic_unigram_matched_v3_wd/0/train_20261102174155.json): SHA-256 `18a200adcc34b32773039a18a21f203980ddc45d85345d6eea6078f614473028`.
- [train_20261102174155.yaml](../../results/thesis/ed/linguistic_unigram_matched_v3_wd/0/train_20261102174155.yaml): SHA-256 `a59f7df75996b9e7757b615ff3f229bf40bdd1aa737ff17cbc926b6c5e4bde36`.
- [0.json](../../artifacts/tokenizers/ed/linguistic/unigram_matched_v3/0.json): SHA-256 `f6ccbb8073ef1db3aac78140e46bdfc1e72b5aec47cbdbf30ffa58bccac6959e`.
- [selection.json](../../artifacts/tokenizers/ed/linguistic/unigram_matched_v3/selection.json): SHA-256 `8c7adfa3157ccf684b33a97c4c8233e2dc5720334c11d7305b6f276b987b53d4`.

**Unigram WI:**

- [train_20261102185535.json](../../results/thesis/ed/linguistic_unigram_matched_v3_wi/0/train_20261102185535.json): SHA-256 `e525a1c12f12399b87159b1ce38668eef6d266988e0e1b66105bd063cf4a9654`.
- [train_20261102185535.yaml](../../results/thesis/ed/linguistic_unigram_matched_v3_wi/0/train_20261102185535.yaml): SHA-256 `bb3af64128e9151234a84fd13ed5346f2e52490f483ac72dbf8f37bc7e3d39ab`.
- [0.json](../../artifacts/tokenizers/ed/linguistic/unigram_matched_v3/0.json): SHA-256 `f6ccbb8073ef1db3aac78140e46bdfc1e72b5aec47cbdbf30ffa58bccac6959e`.
- [selection.json](../../artifacts/tokenizers/ed/linguistic/unigram_matched_v3/selection.json): SHA-256 `8c7adfa3157ccf684b33a97c4c8233e2dc5720334c11d7305b6f276b987b53d4`.

All current fold-0 main, letters-only and compression-matched comparison
results are now recorded. The six drawn-bigram WD/WI runs remain pending.
No training was launched while recording these scores.

## 2026-11-03 — Size-and-compression-matched bigram draws completed

All six drawn-bigram runs completed epochs 0–299. Saved configs exactly
match `size_and_compression_matched/bigram_linguistic_drawn{0,1,2}_{wd,wi}`
launch templates: fold 0, recognition seed 42, batch size 32, 300 epochs,
extracted ED data, and greedy TVA bigram encoding. Each frozen draw has 145
letter bigrams and 224 output classes. Logs include epoch 299 and final
summaries. The current-results overview now has a dedicated fifth table.

### Frozen draw identities

Draws are frequency-weighted samples without replacement from the 389 IAM
letter-pair candidates with at least 20 aligned observations. Alpha and the
accepted seeds were selected using IAM compression only, not ED labels or
recognition results. They share the eligible pool and size with handwriting
but are not ranked by connected rate.

| Draw | Vocabulary-drawing seed | Alpha | IAM chars/token | Bigrams shared with handwriting |
| --- | ---: | ---: | ---: | ---: |
| [0](../../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw0/selection.json) | 2 | 0.542 | 1.335487 | 61 |
| [1](../../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw1/selection.json) | 3 | 0.466 | 1.334800 | 62 |
| [2](../../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw2/selection.json) | 4 | 0.496 | 1.334568 | 60 |

The handwriting target is 1.335293 IAM characters per token; the tolerance
is 0.001. These vocabulary-drawing seeds differ from the fixed recognition
seed 42. All three draws use fold 0, so this is not a fold or training-seed
variance estimate. The [shared draw record](../../artifacts/tokenizers/ed/linguistic/bigram_drawn/draws.json)
also records the rejected candidate seeds.

### Primary scores: CER and WER at the best-CER epoch

Both percentages are from the same epoch, selected by minimum validation CER
with the earliest epoch breaking ties.

| Draw | Setting | Selected epoch | CER (%) | WER (%) | Mean Levenshtein distance |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | WD | 142 | [26.8489](../../results/thesis/ed/linguistic_bigram_drawn0_wd/0/train_20261103092340.json) | 68.5116 | 11.324055666003977 |
| 0 | WI | 283 | [17.8804](../../results/thesis/ed/linguistic_bigram_drawn0_wi/0/train_20261103103617.json) | 47.7694 | 7.47047619047619 |
| 1 | WD | 257 | [26.4153](../../results/thesis/ed/linguistic_bigram_drawn1_wd/0/train_20261103115048.json) | 67.1413 | 11.141153081510934 |
| 1 | WI | 285 | [17.0414](../../results/thesis/ed/linguistic_bigram_drawn1_wi/0/train_20261103130413.json) | 46.0902 | 7.118095238095238 |
| 2 | WD | 239 | [27.2402](../../results/thesis/ed/linguistic_bigram_drawn2_wd/0/train_20261103141840.json) | 67.9205 | 11.489065606361828 |
| 2 | WI | 284 | [17.9169](../../results/thesis/ed/linguistic_bigram_drawn2_wi/0/train_20261103153222.json) | 47.5439 | 7.483809523809524 |

Average sentence length is 42.17693836978131 for WD and 41.76952380952381
for WI. The same-epoch handwriting comparison is in current-results table 5;
its sources are [WD](../../results/thesis/ed/handwriting_bigram_v3_wd/0/train_20261102000404.json)
and [WI](../../results/thesis/ed/handwriting_bigram_v3_wi/0/train_20261102011808.json).

### Commands and saved evidence

Commands use `python main.py -c <config>` from the repository root.

| Draw | Setting | Launch config | Saved config | Saved metrics |
| --- | --- | --- | --- | --- |
| 0 | WD | [bigram_linguistic_drawn0_wd.yaml](../../configs/thesis/ed/size_and_compression_matched/bigram_linguistic_drawn0_wd.yaml) | [train_20261103092340.yaml](../../results/thesis/ed/linguistic_bigram_drawn0_wd/0/train_20261103092340.yaml) | [train_20261103092340.json](../../results/thesis/ed/linguistic_bigram_drawn0_wd/0/train_20261103092340.json) |
| 0 | WI | [bigram_linguistic_drawn0_wi.yaml](../../configs/thesis/ed/size_and_compression_matched/bigram_linguistic_drawn0_wi.yaml) | [train_20261103103617.yaml](../../results/thesis/ed/linguistic_bigram_drawn0_wi/0/train_20261103103617.yaml) | [train_20261103103617.json](../../results/thesis/ed/linguistic_bigram_drawn0_wi/0/train_20261103103617.json) |
| 1 | WD | [bigram_linguistic_drawn1_wd.yaml](../../configs/thesis/ed/size_and_compression_matched/bigram_linguistic_drawn1_wd.yaml) | [train_20261103115048.yaml](../../results/thesis/ed/linguistic_bigram_drawn1_wd/0/train_20261103115048.yaml) | [train_20261103115048.json](../../results/thesis/ed/linguistic_bigram_drawn1_wd/0/train_20261103115048.json) |
| 1 | WI | [bigram_linguistic_drawn1_wi.yaml](../../configs/thesis/ed/size_and_compression_matched/bigram_linguistic_drawn1_wi.yaml) | [train_20261103130413.yaml](../../results/thesis/ed/linguistic_bigram_drawn1_wi/0/train_20261103130413.yaml) | [train_20261103130413.json](../../results/thesis/ed/linguistic_bigram_drawn1_wi/0/train_20261103130413.json) |
| 2 | WD | [bigram_linguistic_drawn2_wd.yaml](../../configs/thesis/ed/size_and_compression_matched/bigram_linguistic_drawn2_wd.yaml) | [train_20261103141840.yaml](../../results/thesis/ed/linguistic_bigram_drawn2_wd/0/train_20261103141840.yaml) | [train_20261103141840.json](../../results/thesis/ed/linguistic_bigram_drawn2_wd/0/train_20261103141840.json) |
| 2 | WI | [bigram_linguistic_drawn2_wi.yaml](../../configs/thesis/ed/size_and_compression_matched/bigram_linguistic_drawn2_wi.yaml) | [train_20261103153222.yaml](../../results/thesis/ed/linguistic_bigram_drawn2_wi/0/train_20261103153222.yaml) | [train_20261103153222.json](../../results/thesis/ed/linguistic_bigram_drawn2_wi/0/train_20261103153222.json) |

### Exact independent minima (secondary record)

Independent minima are retained below; independently best WER is not used in
place of WER at the best-CER checkpoint in the primary tables.

| Draw | Setting | CER `[epoch, fraction]` | WER `[epoch, fraction]` | Levenshtein distance `[epoch, value]` |
| --- | --- | --- | --- | --- |
| 0 | WD | `[142, 0.2684892764553382]` | `[225, 0.6786673831273509]` | `[142, 11.324055666003977]` |
| 0 | WI | `[283, 0.1788043230425464]` | `[248, 0.4764411027568922]` | `[283, 7.47047619047619]` |
| 1 | WD | `[257, 0.264152722130568]` | `[262, 0.6660397635679742]` | `[257, 11.141153081510934]` |
| 1 | WI | `[285, 0.17041360755164395]` | `[285, 0.46090225563909776]` | `[285, 7.118095238095238]` |
| 2 | WD | `[239, 0.27240160263964175]` | `[239, 0.6792047286405158]` | `[239, 11.489065606361828]` |
| 2 | WI | `[284, 0.17916913675954216]` | `[284, 0.47543859649122805]` | `[284, 7.483809523809524]` |

For all WD runs the saved average-sentence-length minimum is
`[0, 42.17693836978131]`; for all WI runs it is `[0, 41.76952380952381]`.

### Interpretation

The handwriting bigram has lower CER and same-checkpoint WER than all three
draws under both WD and WI. The closest draw by CER is draw 1: WD 26.4153%
versus handwriting 26.0665%, and WI 17.0414% versus handwriting 16.8772%.
These smaller gaps must not be called statistically significant on the basis
of one fold and one recognition seed.

Compared with the smaller-vocabulary compression controls, these draws also
hold output-class count constant, so they are more direct controls for which
bigrams are selected. The observation supports a potential benefit from the
connectivity-selected inventory under the tested setup. It does not establish
a causal explanation or generalization across folds: compression is matched
approximately on IAM, token frequencies and composition still differ, and the
recognition split is unchanged across draws.

### Reproducibility identifiers

**Draw 0 WD:**

- [train_20261103092340.json](../../results/thesis/ed/linguistic_bigram_drawn0_wd/0/train_20261103092340.json): SHA-256 `26b32714c9a3a1a67b0c3397cd5b6a20e8fc8b988d42bd139d85788bb19261bc`.
- [train_20261103092340.yaml](../../results/thesis/ed/linguistic_bigram_drawn0_wd/0/train_20261103092340.yaml): SHA-256 `a79d328488f8bf1fda1f038898b2edda4da1a583bfd15020dcf2aa239ea78b98`.
- [0.json](../../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw0/0.json): SHA-256 `a9d4398fb63508f1e327475db7f283c720be95f6371e158172c1d999d5673866`.
- [selection.json](../../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw0/selection.json): SHA-256 `153ab58b0700032d1f7773bdffdd70aba209b70832b835a36dd0c508a17ca4b7`.
- [0.scores.json](../../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw0/0.scores.json): SHA-256 `617a29b9b0c236a2585f5852ab25b053d7a9c776e0f93a8d3673ccb80863fe71`.

**Draw 0 WI:**

- [train_20261103103617.json](../../results/thesis/ed/linguistic_bigram_drawn0_wi/0/train_20261103103617.json): SHA-256 `b72671ba141a01be804fefe3c5ecbc2b7342ba4c309c1fc725e74c4d2ce426d3`.
- [train_20261103103617.yaml](../../results/thesis/ed/linguistic_bigram_drawn0_wi/0/train_20261103103617.yaml): SHA-256 `591f16efa0377db0521470b358ef09aa5163bee06ec0cfc72777779e599b194e`.
- [0.json](../../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw0/0.json): SHA-256 `a9d4398fb63508f1e327475db7f283c720be95f6371e158172c1d999d5673866`.
- [selection.json](../../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw0/selection.json): SHA-256 `153ab58b0700032d1f7773bdffdd70aba209b70832b835a36dd0c508a17ca4b7`.
- [0.scores.json](../../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw0/0.scores.json): SHA-256 `617a29b9b0c236a2585f5852ab25b053d7a9c776e0f93a8d3673ccb80863fe71`.

**Draw 1 WD:**

- [train_20261103115048.json](../../results/thesis/ed/linguistic_bigram_drawn1_wd/0/train_20261103115048.json): SHA-256 `f28a026d5055ebb041ad221c9838532583386be15c9859e96161dc0d1ed5c02b`.
- [train_20261103115048.yaml](../../results/thesis/ed/linguistic_bigram_drawn1_wd/0/train_20261103115048.yaml): SHA-256 `1f8c344ffd8801ae37edbb11d1b5211a1281710a2718e304f733d6ef5ee36a19`.
- [0.json](../../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw1/0.json): SHA-256 `42d41b7463a87bd3b01e5da7bf2e988f5ca062672e008f4ef71a4401712bbe9f`.
- [selection.json](../../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw1/selection.json): SHA-256 `fff5b3339423c0be959bef585d88f531b9248b29174f86b81d4af7b74bd59d6d`.
- [0.scores.json](../../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw1/0.scores.json): SHA-256 `c90575d2336891bbafaa0c7c24f4ead0c77cca06a85bf96dbe3105f92096d703`.

**Draw 1 WI:**

- [train_20261103130413.json](../../results/thesis/ed/linguistic_bigram_drawn1_wi/0/train_20261103130413.json): SHA-256 `b7e259da6957ff699b10f0306184f4aadfc326c00d98d26e643b398db700ef84`.
- [train_20261103130413.yaml](../../results/thesis/ed/linguistic_bigram_drawn1_wi/0/train_20261103130413.yaml): SHA-256 `077b99052581fac016a73cbfe75f66a248fff40e05bbc16e89592cdeee9fba7b`.
- [0.json](../../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw1/0.json): SHA-256 `42d41b7463a87bd3b01e5da7bf2e988f5ca062672e008f4ef71a4401712bbe9f`.
- [selection.json](../../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw1/selection.json): SHA-256 `fff5b3339423c0be959bef585d88f531b9248b29174f86b81d4af7b74bd59d6d`.
- [0.scores.json](../../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw1/0.scores.json): SHA-256 `c90575d2336891bbafaa0c7c24f4ead0c77cca06a85bf96dbe3105f92096d703`.

**Draw 2 WD:**

- [train_20261103141840.json](../../results/thesis/ed/linguistic_bigram_drawn2_wd/0/train_20261103141840.json): SHA-256 `46857420ab63477e7e2b6704bc082c2808f078c44ba97a0abdfa47eee79f3e76`.
- [train_20261103141840.yaml](../../results/thesis/ed/linguistic_bigram_drawn2_wd/0/train_20261103141840.yaml): SHA-256 `f04693ba996ebd5e95a1657b91a270aea5caef7f3ab27628be9bd13da3503137`.
- [0.json](../../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw2/0.json): SHA-256 `73f62e2acc4f7f3b150b581678de95beb0378ad22219f71ee3662202e6bfbd9e`.
- [selection.json](../../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw2/selection.json): SHA-256 `b762dd966871641292c0d6ee9c41c1593a5246bbdb1aac1de33baf1c86c2f2c6`.
- [0.scores.json](../../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw2/0.scores.json): SHA-256 `6e700b96dab24f36dc8a304d0d7024cd1fbe7d7e04bd17e9bc328bdb1fb9a221`.

**Draw 2 WI:**

- [train_20261103153222.json](../../results/thesis/ed/linguistic_bigram_drawn2_wi/0/train_20261103153222.json): SHA-256 `8efc5fe71d9adba0df490a91708ebc24adc658c7a0b359ac5a63d81dce602fb8`.
- [train_20261103153222.yaml](../../results/thesis/ed/linguistic_bigram_drawn2_wi/0/train_20261103153222.yaml): SHA-256 `1cbf4c28254bfa57d8ab090434cfd50ffd45a09b517671212ff2a0d4c1b89cd1`.
- [0.json](../../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw2/0.json): SHA-256 `73f62e2acc4f7f3b150b581678de95beb0378ad22219f71ee3662202e6bfbd9e`.
- [selection.json](../../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw2/selection.json): SHA-256 `b762dd966871641292c0d6ee9c41c1593a5246bbdb1aac1de33baf1c86c2f2c6`.
- [0.scores.json](../../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw2/0.scores.json): SHA-256 `6e700b96dab24f36dc8a304d0d7024cd1fbe7d7e04bd17e9bc328bdb1fb9a221`.

The planned current-method fold-0 main, letters-only, compression-matched and
drawn-bigram screening blocks are now recorded. Next: rerun the compression
analysis with these current results and extend the main comparisons across
five folds. No training or analysis notebook was launched while recording
these scores.


## 2026-10-22 — Compression-matched text-only controls prepared for ED

On ED fold 0, CER rises almost linearly with characters per token (r = +0.97 WD,
+0.98 WI across eight tokenizers, `analyze_ed_compression.ipynb`). Handwriting
tokenizers merge less than their 145-piece text-only partners, so their lower
error may come from compression rather than connectivity evidence.

Two controls keep a prefix of an existing text-only vocabulary, sized so that
their IAM characters per token match the handwriting partner:

| Control | Source prefix | Classes | IAM chars/token (partner) |
| --- | --- | --- | --- |
| `linguistic_bigram_matched` | top 62 IAM-count bigrams | 141 | 1.335 (1.335) |
| `linguistic_bpe_matched` | first 59 text BPE merges | 138 | 1.379 (1.378) |

k minimizes the IAM compression gap (ties to smaller k) on the 5,612 IAM training
lines within the ED alphabet. Truncating BPE merges equals training with budget k;
a full-length prefix segments identically to the source tokenizers. No ED labels
or recognition results were read. Unigram has no such prefix and is not matched.
The controls also have fewer CTC classes than their partners (141/138 vs 224).

Added `tva/compression_matched_tokenizers.py`, fold files under
`artifacts/tokenizers/ed/linguistic/{bigram,bpe}_matched/`, and fold-0 configs
`configs/thesis/ed/{bigram,bpe}_linguistic_matched_{wd,wi}.yaml` (settings equal
`bpe_linguistic_*`). Validation: new unit tests pass (exact rebuild, prefix
equality, compression match, round trip, config loading); both configs completed a
2-epoch CPU smoke run on a synthetic fixture. Recognition training on ED is pending.

## 2026-10-23 — ED fold-0 linguistic versus handwriting comparison

Consolidated comparison of the completed English Dataset (ED) fold-0 runs.
All values below are percentages; lower is better. Each CER value links to
its saved metric file, which also supplies the WER in that row.

| Setting | Tokenizer | Linguistic CER (%) | Handwriting CER (%) | Linguistic WER (%) | Handwriting WER (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| WD | Bigram | [35.96](../../results/thesis/ed/tva_original_wd/0/train_20261003230725.json) | [**24.27**](../../results/thesis/ed/handwriting_wd/0/train_20260923234401.json) | 79.23 | **64.80** |
| WD | BPE | [28.97](../../results/thesis/ed/linguistic_bpe_wd/0/train_20261019101032.json) | [**24.45**](../../results/thesis/ed/handwriting_bpe_wd/0/train_20261008183405.json) | 67.28 | **63.41** |
| WD | Unigram | [30.12](../../results/thesis/ed/linguistic_unigram_wd/0/train_20261019121946.json) | [**24.07**](../../results/thesis/ed/handwriting_unigram_wd/0/train_20261008210048.json) | 70.04 | **63.78** |
| WI | Bigram | [20.93](../../results/thesis/ed/tva_original_wi/0/train_20261004001614.json) | [**16.42**](../../results/thesis/ed/handwriting_wi/0/train_20260924144953.json) | 52.43 | **44.84** |
| WI | BPE | [18.01](../../results/thesis/ed/linguistic_bpe_wi/0/train_20261019111405.json) | [**17.18**](../../results/thesis/ed/handwriting_bpe_wi/0/train_20261008194420.json) | 45.21 | **44.74** |
| WI | Unigram | [18.71](../../results/thesis/ed/linguistic_unigram_wi/0/train_20261019132426.json) | [**16.84**](../../results/thesis/ed/handwriting_unigram_wi/0/train_20261008221323.json) | 46.59 | **45.41** |

CER and WER are independent validation minima over 300 epochs and may come
from different checkpoints. These are single-fold results, not five-fold
averages. A comparison using WER at the minimum-CER epoch will have different
WER values; the checkpoint-selection conventions should not be mixed.

The linguistic bigram is the original TVA bigram trained on IAM. Linguistic
BPE and Unigram are the matched text-only controls using shared training and
segmentation code with handwriting evidence disabled. All learned conditions
use 145 additional pieces and 224 ED CTC classes, with recognition seed 42
and batch size 32.

Handwriting-aware tokenizers have lower CER and WER in all six comparisons;
the absolute improvements are larger in WD than WI. This does not isolate
connectivity as the cause: the compression analysis shows that handwriting
vocabularies merge less than their text-only counterparts. Further folds and
compression-matched controls are needed to assess robustness and explanation.
The character baseline remains better than these subword conditions on fold 0.

This entry summarizes existing runs. No training or metric files were changed.

## 2026-10-25 — All ED configs read the extracted files

Switched the 12 remaining ZIP-backed configs (`character_{wd,wi}`,
`bigram_tva_original_*`, `bigram_linguistic_letters_*`, `bigram_handwriting_*`,
`bpe_handwriting_*`, `unigram_handwriting_*`) to `dataset_format: json-directory`
and `dir_dataset: data/tva/ed/gold_wd` or `gold_wi`, like every other ED
condition. Training settings, tokenizers, folds and result directories are
unchanged. As recorded on 2026-10-19, the extracted files are byte-identical
to the archive members and both loaders produce identical arrays, token IDs and
tensors, so completed ZIP-backed runs remain comparable. All 26 ED configs now
differ only in tokenizer, tokenizer directory and result directory (plus
`idx_fold: -1` for the two all-fold character configs); `tests/test_ed_configs.py`
enforces this.

## 2026-10-25 — Compression-matched bigram built from the TVA letters-only bigram

`bigram_matched` now keeps the top bigrams of `ed/linguistic/bigram_letters`
(TVA's `BigramTokenizer`, `letters_only=True`) instead of the archived custom
IAM-frequency bigram. Both sources hold the same 145 letter pairs, but TVA counts
each distinct IAM line once while the archive counted every line, so the
ranking differs. k is still 62 (IAM 1.336026 vs handwriting 1.335293
characters per token; previously 1.335248). One pair changes (`et` out, `ot`
in; they were tied in the archive), and token IDs now follow TVA's rank order,
so the vocabulary is not byte-identical to the previous file. The file is in
TVA's own bigram format and is byte-identical to
`BigramTokenizer.train(..., 141, letters_only=True)` on the IAM lines with
`PYTHONHASHSEED=42`. Its runs move to `linguistic_bigram_matched_v2_{wd,wi}`;
any earlier `linguistic_bigram_matched_*` results used the previous vocabulary.

## 2026-10-25 — ED configs grouped by experiment

The 26 configs in `configs/thesis/ed/` moved into one folder per experiment;
file names and contents are unchanged, and `configs/thesis/ed/README.md` lists
what each folder tests:

- `character/`: `character_tva_*`, `character_*`, `character_*_extracted_cv`
- `subword_comparison/`: `bigram_tva_original_*`, `bigram_handwriting_*`,
  `bpe_linguistic_*`, `bpe_handwriting_*`, `unigram_linguistic_*`,
  `unigram_handwriting_*`
- `letters_only/`: `bigram_linguistic_letters_*`
- `compression_matched/`: `bigram_linguistic_matched_*`, `bpe_linguistic_matched_*`
- `unigram_trainer/`: `unigram_linguistic_em_*`

Paths to configs in earlier entries refer to the flat layout.

## 2026-10-25 — Redundant character_tva configs removed

`character_tva_{wd,wi}.yaml` equalled `character_{wd,wi}.yaml` except for the
result directory: `character_{wd,wi}` had `dir_tokenizer: null`, which
`main.load_configured_tokenizer` resolves to the same
`artifacts/tokenizers/ed/character/char/0.json` that `character_tva` named
explicitly. The `character_tva` pair was removed, and `character_{wd,wi}` now
name the file explicitly. Their result directories (`character_{wd,wi}`) are
unchanged; saved configs with `dir_tokenizer: null` still load the same file.

## 2026-10-25 — Linguistic bigram configs renamed

`subword_comparison/bigram_tva_original_{wd,wi}.yaml` are now
`subword_comparison/bigram_linguistic_{wd,wi}.yaml`, matching
`bigram_handwriting`, `bpe_linguistic` and `unigram_linguistic`. The tokenizer is
still TVA's original bigram (`artifacts/tokenizers/ed/linguistic/bigram`), and
contents, including the result directories `results/thesis/ed/tva_original_{wd,wi}`,
are unchanged.

## 2026-10-25 — ED audit uses config tokenizer keys

`python -m tva.handwriting.audit` no longer has its own tokenizer kinds
(`--tokenizer-kind handwriting|linguistic|original|bpe|unigram`, where
`linguistic` meant the archived custom bigram and `original` TVA's bigram).
`--tokenizer` and `--dir-tokenizer` now take a config's `tokenizer` and
`dir_tokenizer` values and load through `tva/tokenizer_factory.py`, so every
condition can be audited by its own key. The archived bigram stays loadable as
`linguistic_bigram_greedy`. Commands in earlier entries use the former options.

## 2026-10-25 — Compression-matched Unigram

Added `ed/linguistic/unigram_matched` and
`compression_matched/unigram_linguistic_matched_{wd,wi}.yaml` (results:
`linguistic_unigram_matched_{wd,wi}`). A Unigram vocabulary has no learned
order, so instead of a prefix the control retrains the text-only Unigram EM
(`UnigramEMTokenizer`: frequency seeds, same EM, pruning and IAM lines as the
handwriting Unigram) with a budget of k pieces, for every k = 0..145. k = 55
is closest to the handwriting Unigram on IAM (1.367267 vs 1.364615 characters
per token; k = 54 gives 1.360622); 134 classes. Compression rises with k in
uneven steps with a few dips of at most 0.0035, because each budget is a new
training, so the match is looser than for bigram and BPE. `selection.json`
keeps the compression for all 146 budgets; k = 145 reproduces the frozen
`unigram_em` file byte for byte. The control differs from the handwriting
Unigram only in the connectivity evidence, at equal compression.

## 2026-10-31 — Size- and compression-matched bigram draws

The compression-matched bigram (top 62, 141 classes) was on par with the
handwriting bigram (224 classes) on ED fold 0 (one run each), but it differs from it in both
the bigrams chosen and the number of classes. Added
`ed/linguistic/bigram_drawn/draw{0,1,2}` and
`size_and_compression_matched/bigram_linguistic_drawn{0,1,2}_{wd,wi}.yaml`
(results: `linguistic_bigram_drawn{0,1,2}_{wd,wi}`), built by
`tva/drawn_bigram_tokenizers.py`.

Each draw keeps 145 bigrams (224 classes) from the handwriting bigram's 389
candidates (letter bigrams with at least 20 aligned IAM observations), drawn
without replacement with probability proportional to count^α, where count is
the bigram's occurrences in the unique IAM training lines (Gumbel top-k,
`random.Random(seed)`). α is the value on a 0.001 grid in [0, 2] whose IAM
characters per token is closest to the handwriting bigram's 1.335293. Uniform
draws (α = 0) give 1.216 ± 0.026 over 20 seeds, far below it, so pure random
draws cannot match compression. Seeds are tried in order and a draw is kept if
it is within 0.001:

| Draw | Seed | α | IAM characters per token | Shared with handwriting |
| --- | --- | --- | --- | --- |
| 0 | 2 | 0.542 | 1.335487 | 61 |
| 1 | 3 | 0.466 | 1.334800 | 62 |
| 2 | 4 | 0.496 | 1.334568 | 60 |

Seeds 0 (1.336587) and 1 (1.337472) were skipped; `draws.json` records them.
Files use the handwriting bigram's layout (characters, then bigrams
alphabetically) in TVA's `BigramTokenizer` format and encode greedily, so a
draw differs from the handwriting bigram only in which bigrams it holds.
`tests/test_drawn_bigram_tokenizers.py` rebuilds all files byte for byte.

## 2026-11-01 — ED fold-0 updated subword, Unigram EM and letters-only results

User-reported recognition results for the updated tokenizer artifacts introduced
in `f90953f`/`445d94f`. All ten supplied `best` summaries were checked against
local saved metric files: every metric value and its epoch match exactly, and
each run contains epochs 0–299. The commands were of the form
`python main.py -c <config>`; the config and metric-file links below identify
each run. Configured settings are fold 0, seed 42, batch size 32, 300 epochs,
and the extracted ED WD/WI datasets. This entry records existing results;
no recognition training or tokenizer training was launched.

These BPE/Unigram runs belong to the updated artifacts and must be reported
separately from the earlier custom-tokenizer scores. The existing linguistic
and handwriting bigram fold-0 results are reused: their tokenization did not
change. The character baseline is unchanged.

### Commands, output directories and saved runs

Every config below is relative to the repository root. Each saved metric link
is under its configured `dir_work/0/` directory.

| Condition | Config passed to `python main.py -c` | Saved metrics |
| --- | --- | --- |
| `bpe_linguistic_wd` | [subword_comparison/bpe_linguistic_wd.yaml](../../configs/thesis/ed/subword_comparison/bpe_linguistic_wd.yaml) | [train_20261026092230.json](../../results/thesis/ed/linguistic_bpe_v2_wd/0/train_20261026092230.json) |
| `bpe_linguistic_wi` | [subword_comparison/bpe_linguistic_wi.yaml](../../configs/thesis/ed/subword_comparison/bpe_linguistic_wi.yaml) | [train_20261026103942.json](../../results/thesis/ed/linguistic_bpe_v2_wi/0/train_20261026103942.json) |
| `bpe_handwriting_wd` | [subword_comparison/bpe_handwriting_wd.yaml](../../configs/thesis/ed/subword_comparison/bpe_handwriting_wd.yaml) | [train_20261026120710.json](../../results/thesis/ed/handwriting_bpe_v2_wd/0/train_20261026120710.json) |
| `bpe_handwriting_wi` | [subword_comparison/bpe_handwriting_wi.yaml](../../configs/thesis/ed/subword_comparison/bpe_handwriting_wi.yaml) | [train_20261026131408.json](../../results/thesis/ed/handwriting_bpe_v2_wi/0/train_20261026131408.json) |
| `unigram_handwriting_wd` | [subword_comparison/unigram_handwriting_wd.yaml](../../configs/thesis/ed/subword_comparison/unigram_handwriting_wd.yaml) | [train_20261026152016.json](../../results/thesis/ed/handwriting_unigram_v2_wd/0/train_20261026152016.json) |
| `unigram_handwriting_wi` | [subword_comparison/unigram_handwriting_wi.yaml](../../configs/thesis/ed/subword_comparison/unigram_handwriting_wi.yaml) | [train_20261026163746.json](../../results/thesis/ed/handwriting_unigram_v2_wi/0/train_20261026163746.json) |
| `unigram_linguistic_em_wd` | [unigram_trainer/unigram_linguistic_em_wd.yaml](../../configs/thesis/ed/unigram_trainer/unigram_linguistic_em_wd.yaml) | [train_20261026175409.json](../../results/thesis/ed/linguistic_unigram_em_wd/0/train_20261026175409.json) |
| `unigram_linguistic_em_wi` | [unigram_trainer/unigram_linguistic_em_wi.yaml](../../configs/thesis/ed/unigram_trainer/unigram_linguistic_em_wi.yaml) | [train_20261026185955.json](../../results/thesis/ed/linguistic_unigram_em_wi/0/train_20261026185955.json) |
| `bigram_linguistic_letters_wd` | [letters_only/bigram_linguistic_letters_wd.yaml](../../configs/thesis/ed/letters_only/bigram_linguistic_letters_wd.yaml) | [train_20261026201847.json](../../results/thesis/ed/linguistic_bigram_letters_wd/0/train_20261026201847.json) |
| `bigram_linguistic_letters_wi` | [letters_only/bigram_linguistic_letters_wi.yaml](../../configs/thesis/ed/letters_only/bigram_linguistic_letters_wi.yaml) | [train_20261027151924.json](../../results/thesis/ed/linguistic_bigram_letters_wi/0/train_20261027151924.json) |

### Exact reported minima

CER and WER below are fractions, exactly as reported by `best`; epochs are
zero-based. CER and WER are independently selected validation minima and
usually come from different checkpoints. The Levenshtein distance is the
mean edit distance, not a corpus-total edit count. Average sentence length
is `[0, 42.17693836978131]` for every WD run and
`[0, 41.76952380952381]` for every WI run.

| Condition | CER `[epoch, value]` | WER `[epoch, value]` | Levenshtein distance `[epoch, value]` |
| --- | --- | --- | --- |
| `bpe_linguistic_wd` | `[149, 0.2790949799670045]` | `[203, 0.6765180010746911]` | `[149, 11.771371769383698]` |
| `bpe_linguistic_wi` | `[276, 0.1709608281271376]` | `[266, 0.43333333333333335]` | `[276, 7.140952380952381]` |
| `bpe_handwriting_wd` | `[283, 0.24888050907376855]` | `[202, 0.6445459430413756]` | `[283, 10.497017892644136]` |
| `bpe_handwriting_wi` | `[281, 0.16703908066943318]` | `[266, 0.44411027568922307]` | `[281, 6.977142857142857]` |
| `unigram_handwriting_wd` | `[285, 0.2425170869667688]` | `[249, 0.6359484148307362]` | `[285, 10.228628230616302]` |
| `unigram_handwriting_wi` | `[261, 0.1671302840986821]` | `[291, 0.4521303258145363]` | `[261, 6.980952380952381]` |
| `unigram_linguistic_em_wd` | `[142, 0.3097808154607589]` | `[254, 0.7055346587855992]` | `[142, 13.065606361829026]` |
| `unigram_linguistic_em_wi` | `[277, 0.1833644945049934]` | `[274, 0.4568922305764411]` | `[277, 7.659047619047619]` |
| `bigram_linguistic_letters_wd` | `[227, 0.31944378977138815]` | `[231, 0.706609349811929]` | `[227, 13.473161033797217]` |
| `bigram_linguistic_letters_wi` | `[242, 0.18021797619590496]` | `[299, 0.46115288220551376]` | `[242, 7.527619047619048]` |

### Paired comparison

Percentages below use the independent minima above. Positive improvements
mean the handwriting result is lower; values are percentage points (pp).
The Unigram comparator here is the text-only EM trainer (`unigram_em`),
which is distinct from TVA/Hugging Face Unigram and from the 55-piece
compression-matched Unigram. The letters-only bigram comparison reuses the
existing handwriting bigram metrics.

| Pair | Setting | Linguistic CER (%) | Handwriting CER (%) | CER improvement (pp) | Linguistic WER (%) | Handwriting WER (%) | WER improvement (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BPE | WD | 27.9095 | 24.8881 | +3.0214 | 67.6518 | 64.4546 | +3.1972 |
| BPE | WI | 17.0961 | 16.7039 | +0.3922 | 43.3333 | 44.4110 | -1.0777 |
| Unigram EM | WD | 30.9781 | 24.2517 | +6.7264 | 70.5535 | 63.5948 | +6.9586 |
| Unigram EM | WI | 18.3364 | 16.7130 | +1.6234 | 45.6892 | 45.2130 | +0.4762 |
| Letters-only bigram | WD | 31.9444 | 24.2706 | +7.6738 | 70.6609 | 64.8039 | +5.8571 |
| Letters-only bigram | WI | 18.0218 | 16.4212 | +1.6006 | 46.1153 | 44.8371 | +1.2782 |

Reused handwriting bigram sources:
[WD](../../results/thesis/ed/handwriting_wd/0/train_20260923234401.json) and
[WI](../../results/thesis/ed/handwriting_wi/0/train_20260924144953.json).

Handwriting has lower CER in all six pairs, but BPE WI has higher WER
(44.4110% versus 43.3333%). The absolute CER gains are larger in WD than WI
for each pair. These are single-fold observations, not five-fold averages or
a demonstration that connectivity alone causes the differences. Equal learned
piece counts do not imply equal compression. Conversely, the separate
compression-matched controls use fewer classes, so they change vocabulary size
as well as compression.

### Coverage and outstanding results

- Recorded ten distinct runs: four BPE, two handwriting Unigram, two text-only
  Unigram EM, and two letters-only linguistic bigram. The repeated EM WD command
  in the supplied message is one run, not an additional result.
- The original Step 1 list still lacks the standard TVA/Hugging Face linguistic
  Unigram WD/WI results:
  [`subword_comparison/unigram_linguistic_wd.yaml`](../../configs/thesis/ed/subword_comparison/unigram_linguistic_wd.yaml)
  and [`subword_comparison/unigram_linguistic_wi.yaml`](../../configs/thesis/ed/subword_comparison/unigram_linguistic_wi.yaml).
  Their configured `linguistic_unigram_v2_{wd,wi}/0/` directories contain no
  local metric summaries at recording time. The supplied EM pair completes the
  separate trainer-control comparison; it does not fill these two conditions.
- No new bigram-pair or character runs are required for these unchanged
  tokenizers. Both letters-only runs and both EM runs have all four reported
  metrics, so nothing is missing within those supplied conditions.
- Compression-matched recognition scores were not supplied in this message
  and are outside this entry.


## Original TVA linguistic bigram trained on IAM — notebook and pre-training audit

- Date: 2026-10-03
- Notebook: `train_iam_tva_bigram_tokenizer.ipynb`, following the existing
  `train_tokenizers.ipynb` factory/train/load workflow.
- Native artifact:
  `artifacts/tokenizers/ed_iam_tva_original_bigram_greedy_v1.json`.
- Artifact SHA-256:
  `796a676bcfe4087acfdebf795a5e9797a8dd05ff93054d9e72de14e4d44eb73f`.
- Provenance and full comparison are saved beside the artifact as
  `ed_iam_tva_original_bigram_greedy_v1.provenance.json` and
  `ed_iam_tva_original_bigram_greedy_v1.audit.json`.

### Method

The notebook authenticates the existing IAM `labels.pkl` and complete
training selection manifest using their pinned hashes and every selected
transcription hash. All 5,694 training lines are represented in a temporary,
one-fold TVA `train.json`; the original `BigramTokenizer.train()` reduces
them to 5,337 unique complete labels. No IAM validation/test labels enter
tokenizer training. Raw training text is retained without additional
normalization, filtering, lowercasing, or stripping.

The original trainer counts every adjacent pair and uses
`Counter.most_common`, with original greedy encoding at runtime. Its
implementation is unchanged. Blank plus the existing 78-character ED alphabet
leave 145 bigram slots in a 224-class vocabulary. Selected unrestricted pairs
are checked for ED alphabet compatibility, with no silent filtering.

A subprocess launched with `PYTHONHASHSEED=42` makes the original set iteration
and encounter-order tie behavior reproducible under recorded Python 3.11.15.
Two training executions produced byte-identical artifacts. This retains the
original algorithm; it does not introduce lexical tie-breaking. There are
1,397 candidate pairs. The selection boundary count is 385, shared by
`fi`, `ig`, and `ke`; hash seed/Python details therefore matter to exact
membership and token IDs. Provenance records the trainer-source hash.

### Vocabulary and ED segmentation comparison

Original TVA selects 109 ASCII-letter pairs and 36 non-letter pairs.
Of the latter, 35 contain a space and three contain punctuation; these
categories overlap. No selected pair contains a digit. This candidate policy
differs from the handwriting and custom linguistic letter-pair conditions.

| Vocabulary pair | Shared bigrams (of 145 each) |
| --- | ---: |
| Original TVA / handwriting | 58 |
| Original TVA / custom linguistic | 109 |
| Handwriting / custom linguistic | 72 |

Both authenticated ED archives contain the same 2,550 labeled records with
106,087 characters. All three tokenizers reconstructed all records exactly,
with zero blank targets and zero round-trip failures. Per-archive totals are
identical because the records are identical; they are not independent samples.

| Condition | Encoded tokens per archive | Mean tokens per record | Reduction from characters |
| --- | ---: | ---: | ---: |
| Original TVA on IAM | 70,766 | 27.75 | 33.29% |
| Custom linguistic on IAM | 79,078 | 31.01 | 25.46% |
| Handwriting on IAM | 85,153 | 33.39 | 19.73% |

Original TVA differs in token-string segmentation from the custom comparator
on 2,427 records and from handwriting on 2,505 records. The audit also saves
all five supplied WD/WI train/validation-fold token totals and example
segmentations. ED labels are first read after tokenizer selection and freezing.

### Interpretation and next step

This is a separate linguistic baseline, not a replacement for the custom
comparator or its completed results. Both counting and candidate eligibility
differ, so outcomes cannot isolate either factor alone. Target compression
does not establish recognition accuracy. The handwriting minimum-count 20 and
connected-rate 0.5 selection thresholds remain provisional limitations.

The artifact loads using `tokenizer: bigram` and the native JSON path above.
Recognition training has not been launched and no recognition config was
created for this condition. A future manual run must use a separate result
directory and match the saved ED study protocol: batch 32, seed 42, 300 epochs,
BLConv-B + BiLSTM-B, seven channels, standard augmentation, no concatenation.
Some older templates still specify batch 64. The supervisor's OnHW-trained
transfer setup still requires its exact tokenizer/config/scores for comparison.

## 2026-10-04 — Original TVA-on-IAM ED fold-0 results verified

Recorded the completed manual original-TVA linguistic recognition runs for
ED WD and WI fold 0. Both result files contain exactly epochs 0–299.
Their saved configs confirm batch 32, seed 42, 300 epochs, 30 warmup epochs,
learning rate 0.001, BLConv-B + BiLSTM-B, seven input channels, standard
augmentation, no concatenation, and the shared frozen IAM native bigram
tokenizer. Vocabulary selection did not use ED labels.

Native tokenizer SHA-256:
`796a676bcfe4087acfdebf795a5e9797a8dd05ff93054d9e72de14e4d44eb73f`.

### Original TVA linguistic metrics

| Split | Metric | Raw value | Percent | Epoch |
| --- | --- | ---: | ---: | ---: |
| WD | CER | 0.3595569172755126 | 35.96% | 191 |
| WD | WER | 0.7923159591617410 | 79.23% | 224 |
| WI | CER | 0.20931187012631675 | 20.93% | 250 |
| WI | WER | 0.5243107769423558 | 52.43% | 258 |

Minimum validation Levenshtein distance was 15.165009940357853 for WD
(epoch 191) and 8.742857142857142 for WI (epoch 250).
Average validation reference length was 42.17693836978131 characters for WD
and 41.76952380952381 for WI. These lengths are reference statistics, not
optimized model scores. Best CER and WER are selected independently and
need not occur at the same epoch.

### Matched fold-0 comparison

All values below are independently best validation CER/WER from the saved
300-epoch runs. The custom comparator is a retained historical condition;
its results are not reassigned to original TVA.

| Condition | WD CER | WD WER | WI CER | WI WER |
| --- | ---: | ---: | ---: | ---: |
| Character | 15.83% | 54.65% | 13.77% | 42.31% |
| IAM handwriting bigram | 24.27% | 64.80% | 16.42% | 44.84% |
| Custom IAM linguistic bigram | 32.20% | 71.17% | 18.60% | 47.49% |
| Original TVA-on-IAM linguistic bigram | 35.96% | 79.23% | 20.93% | 52.43% |

Handwriting has lower error than original TVA by 11.69 CER and 14.43 WER
percentage points on WD, and 4.51 CER and 7.59 WER points on WI.
Character remains the best tested condition on both splits. Original TVA is
also worse than the earlier custom linguistic comparator on this fold.

This confirms that using the original TVA algorithm on IAM does not improve
the fold-0 linguistic baseline in these runs. Original TVA has shorter
encoded ED targets than both other bigram vocabularies, but lower target
counts did not translate into lower recognition error here. This is an
observed association, not an explanation of the cause.

The evidence is one fold and one seed for each split. Complete the remaining
folds before generalizing the ranking. Vocabulary selection conditions differ
in candidate eligibility and counting/connection evidence; these results do
not isolate a causal effect of handwriting connectivity. The handwriting
selection thresholds remain provisional. The supervisor's OnHW-trained
transfer experiment still requires its artifact, config, and scores for a
direct comparison.

### Saved run evidence

WD directory: `results/thesis/ed/tva_original_wd/0/`.

| File | SHA-256 |
| --- | --- |
| `train_20261003230725.json` | `9a8001737de89c96a99ee7613edbb7084a05538bb33c27750d7da1842026ae52` |
| `train_20261003230725.yaml` | `2fd3627b42468032d9c04cd9abd0b11cec39b662d7aafe11d9bb9a98a417b59b` |
| `checkpoints/best_cer.pth` | `40ca32849769ed7a7bcd971ed94930dcd60daea31beb27be9b73470dbffb89c1` |
| `checkpoints/best_wer.pth` | `b571999fb3f8f76544bc6f7627b81994f80a2b57920b724287351dc736e4822d` |

WI directory: `results/thesis/ed/tva_original_wi/0/`.

| File | SHA-256 |
| --- | --- |
| `train_20261004001614.json` | `c25d59a60ee3db7b6edf586da6c44b8c3b135ad7638fa553d49bbb9832238c07` |
| `train_20261004001614.yaml` | `60d9d9c41de45064c0b6af5c56513036cd0e3c915c53da4960d87abc79be8f15` |
| `checkpoints/best_cer.pth` | `48e17ec8c5d1a9f6b1a32440948f2afb90f93df6ed2087f63a42d45cbd4b1e28` |
| `checkpoints/best_wer.pth` | `304b16fc435bfa51ed6fc85228a24edb6c7e83554de9e34721acde49c8018865` |

Metrics were read from the saved per-run JSON `best` entries; the generic
`evaluate.py` summary currently reports WER at the best-CER epoch for
training runs, which is a different convention. Use the independent minima
above consistently when comparing with the previous thesis tables.
External backup location/checksum is not yet recorded.

No tokenizer policy, training config, saved result, or checkpoint was changed
during verification. No additional recognition run, commit, or push was
performed.


## 2026-10-17 — English ED extracted-file dataset preparation

Extracted the authenticated English ED archives into `data/tva/ed/gold_wd/`
and `data/tva/ed/gold_wi/` for use with the standard OnHW-style `HRDataset`
loader. Source archives remain unchanged. This changes storage access only:
no resampling, channel selection, label normalization, split regeneration,
or signal conversion was applied. Original filenames, CSV bytes, annotations,
statistics and fold order were preserved.

Each distribution contains 2,550 recordings and 2,561 archived files, about
933.5 MiB uncompressed (about 1.82 GiB combined). All 5,122 extracted archive
files passed SHA-256 comparison against their decompressed source bytes.
Parsed all 5,100 CSV files as float32 and verified nonempty, finite,
seven-channel sequences. Both annotation files in each distribution retain
the original five-fold metadata and every referenced recording exists.

| Distribution | Source archive SHA-256 | Extraction manifest SHA-256 |
| --- | --- | --- |
| WD | `edaf78b0f422f719bbb13153249a5a6667a814d6f5a8d7d0d2ba02535ae55a3e` | `397677f2d5a03e31b3c6a7154ccd44bc3a689b77a0b902a6b5eb4aa4f7c6fca1` |
| WI | `0ba1b8e5d53c7208bbdc4a43cfb701ed6a1d27be382a23ba0aaade8cb3283304` | `3f91aa7b2cf1dfd4afbada8d4d72f884a7ea6db323d66801d875db8170905ca0` |

The per-distribution `extraction_manifest.json` records every archived file's
relative path, byte count, and SHA-256. Combined verification is recorded in
`data/tva/ed/extraction_verification.json`. Data and manifests remain under the
Git-ignored dataset directory.

Added `configs/thesis/ed/character_wi_extracted_cv.yaml` and
`configs/thesis/ed/character_wd_extracted_cv.yaml`. Compared with the respective
completed rerun protocol, only `dataset_format`, `dir_dataset`, and `dir_work`
differ: `json-directory`, the extracted distribution directory, and a new
`character_wi_extracted_cv` or `character_wd_extracted_cv` results directory.
All training hyperparameters and token vocabularies remain identical. These
new configurations do not use the ZIP-only `TVA_ED_DATASET_DIR` override.

Validation through `main.build_dataset`: 120 exact comparisons across WD/WI,
all five folds, train/validation, cache on/off, using three samples per
combination. Raw signal arrays, encoded labels and normalized/padded tensors
matched the ZIP loader exactly; annotations matched and batch collation
returned seven-channel inputs. Both full five-fold CV dry runs passed without
creating recognition results. No model training was launched. Existing run
configs, checkpoints, scores, tokenizer files and ZIP loader code were not
changed. Extraction and configuration usage are documented in `docs/SETUP.md`.

## 2026-10-17 — ED analysis notebook updated for extracted data

Updated `analyze_ed.ipynb` to read `data/tva/ed/gold_wd/` and `gold_wi/`
through normal files rather than opening the source ZIP archives. Removed the
stale Windows Downloads ZIP default and stale tokenizer artifact paths. The
optional `TVA_ED_EXTRACTED_DIR` override points to the extracted root;
`TVA_ED_DATASET_DIR` remains specific to ZIP-backed training.

The notebook now verifies all 5,122 extracted archived files against their
extraction manifests, dataset metadata and canonical raw-record identity,
all five train/validation partitions, sample disjointness, WI writer separation,
and exactly-once validation coverage. It reports shared label prompts
separately from writer/sample leakage and keeps raw labels unchanged.

Added WD/WI train/validation character-frequency plots for the configurable
fold (default 0), plus all-fold total variation, base-2 Jensen–Shannon
divergence and missing-character tables. Retained label-length, global
sequence-length and deterministic 128-recording channel analyses, reading all
inputs from the extracted dataset. Channel estimates remain labelled as
sampled statistics.

Updated coverage comparisons to the configured 79-class character tokenizer,
current IAM handwriting-aware Bigram and original TVA-on-IAM linguistic
Bigram. All 2,550 raw labels round-trip without blank IDs for each tokenizer.
No tokenizer is fitted or selected using ED labels. The retired custom
linguistic condition is not substituted for the active original-TVA condition.

Added the completed `character_wi_cv_rerun` and `character_wd_cv_rerun`
results, explicitly retaining their historical ZIP-backed provenance. Reads
original metrics, checks 300 epochs and saved configs, verifies validation
label order, and recomputes paired CER/WER at the minimum-CER epoch. The means
and population standard deviations match the independently verified
`ed_char_cv_rerun_summary_20261017.json` within 1e-12 percentage points.
Missing recognition files skip that entire split rather than producing an
incomplete-fold aggregate, so dataset-only analysis remains usable on another
machine.

Executed all ten code cells successfully in the TVA Jupyter kernel, saved
outputs inline, and inspected the new distribution and recognition plots.
Six PNG figures and `analysis_summary.json` are exported under the Git-ignored
`results/ed_analysis/` directory, including input/artifact/result provenance
hashes and computed values. No model training, extraction, signal rewriting,
or tokenizer fitting occurs in the notebook. Dataset manifests, tokenizer
artifacts and completed training results remain unchanged.

## 2026-10-17 — Remove superseded ED character launch templates

Removed four redundant YAML files from `configs/thesis/ed/`:
`character_wd_cv.yaml`, `character_wi_cv.yaml`,
`character_wd_cv_rerun.yaml`, and `character_wi_cv_rerun.yaml`.
The first pair differed from the character fold-0 templates only in fold
selection; the second pair additionally selected the completed rerun output
directories. Their launch role is superseded by the extracted-data CV configs.

Retained 12 configs: WD/WI pairs for single-fold ZIP-backed character,
all-fold extracted character, handwriting Bigram, original TVA/IAM text
Bigram, handwriting BPE, and handwriting Unigram. Existing methods and
scientific settings were not changed.

Before removal, verified all ten completed rerun YAML snapshots exactly
match their corresponding historical launch protocol and fold index.
`analyze_ed.ipynb` now uses the saved fold-0 snapshot as its historical
reference, checks all other fold snapshots against it, and checks shared
scientific settings against the current extracted-character protocol. Thus
historical score verification does not require obsolete launch templates.
Historical paths in earlier experiment-log entries remain the paths recorded
at the time of those experiments; the exact effective configs remain with
their original results.

Validation: all four ED character-baseline tests and all six ED matrix-launcher
tests passed. Re-executed all ten notebook code cells successfully after
removing the files; aggregate CER/WER still match the verified result summary.
Remaining tokenizer artifact references and extracted dataset paths resolve.
No active source references to the removed templates remain. Updated README
configuration guidance; saved results, datasets and tokenizers were preserved.

## 2026-10-17 — Handwriting tokenizer encoding/CTC inspection notebook

Added `inspect_handwriting_tokenizers.ipynb`, a CPU-only interactive notebook
for manually inspecting frozen handwriting tokenizer encoding and prediction
decoding. It loads the actual ED greedy Bigram, handwriting BPE, handwriting
Unigram, and historical OnHW utility-Bigram artifacts through TVA's factory.
Editable text/model settings display NFC normalization, segmentation pieces,
character offsets, IDs, metadata where available, and decoded text. A compact
comparison handles unsupported alphabets explicitly without deleting text.

The prediction example calls the production `BestPath` decoder on simulated
scores or user-provided frame IDs / [time, vocabulary] tensors, with optional
valid-length trimming. Intermediate argmax IDs, adjacent-repeat collapse,
blank removal and final text are visible. It distinguishes target decoding
from frame-level CTC decoding and warns that token IDs/artifacts must match the
recognizer checkpoint. Simulated scores demonstrate mechanics and are not
recognition evidence; no recognizer or tokenizer is trained.

Validation: executed all six code cells and saved outputs inline. Checked
English sentence/punctuation/digit input under all three ED models, a word
under the historical OnHW model, and empty input. All 16 all-blank/repeated/
blank-separated CTC cases passed, repeated target IDs remained intact, and
invalid IDs were rejected for all four tokenizers. SHA-256 checks confirmed
frozen artifact files remained unchanged. No dataset or checkpoint is required.
README links to the new playground.

## 2026-10-17 — Simple ED linguistic Bigram frequency notebook

Added `analyze_ed_linguistic_bigrams.ipynb` with four code cells: select the
WD/WI protocol and fold, load the original TVA/IAM linguistic Bigram, count
emitted bigram tokens, and display a table plus frequency plots. It reads the
extracted ED annotations directly and uses the actual greedy encoder.
Singleton and CTC blank IDs are excluded; raw case, spaces, punctuation and
recording multiplicity are retained. Frequencies describe emitted tokens,
not all overlapping adjacent-character candidates. No vocabulary is fitted.

The table includes token IDs, train/validation/total counts and overall
relative frequency. Plots compare train/validation frequencies normalized
by their respective bigram totals and show a count histogram across all
145 vocabulary bigrams, including zero-count entries if present. `TOP_N`
controls the displayed rows and rank plot; the histogram always covers the
full vocabulary. No export framework, recognition loading or extra audit
pipeline is added to this notebook.

Executed all four code cells and retained outputs inline. Default WD fold 0
contains 2,047 training and 503 validation recordings, emitting 28,080 and
7,241 bigram tokens respectively (35,321 total). All 145 vocabulary bigrams
occur. The five most common emitted tokens are `e ` (1,427), `s ` (942),
`t ` (877), `th` (739) and `n ` (697), with spaces preserved.

Independent verification outside the notebook confirmed identical pooled
counts against all 2,550 canonical records for every WD/WI fold. Training
and validation together therefore count the dataset once. Original data,
vocabularies and recognizer results remain unchanged. README links to the
notebook.

Frequency-notebook follow-up: WD and WI are now both displayed by default
using `SPLITS = ['wd', 'wi']`, retaining the four-code-cell structure. Each
protocol has its own count table and a side-by-side train/validation frequency
plot. The pooled histogram is shown once because both protocols contain the
same recordings and emit the same 35,321 total bigram tokens. Default WI fold 0
contains 2,025 train and 525 validation records, emitting 27,961 and 7,360
bigram tokens respectively. Re-executed all four cells and confirmed WD and WI
tables plus both figures are saved inline.

## 2026-10-17 — Individual handwriting prediction-decoding notebook

Added `analyze_handwriting_predictions.ipynb`, a simple five-code-cell
notebook for actual per-record inference and decoding. Editable settings select
ED handwriting Bigram/BPE/Unigram, WD/WI, a completed fold, validation sample,
checkpoint and device (CPU by default). It loads a saved model configuration
and checkpoint, uses the matching canonical frozen tokenizer and extracted
validation recording, and applies standard HRDataset normalization/padding
with augmentation disabled. Older saved Bigram runs predate the ZIP-loader
`ed_distribution` field and refer to former artifact names; the notebook uses
the selected run directory and current matching method config to locate the
frozen artifact, with tokenizer-key and category agreement checks. Original
saved configs and artifacts are not rewritten.

Displays the reference text, actual CTC-surviving prediction IDs and pieces,
reference token IDs/pieces, per-record CER/WER and a short frame-level table.
The frame table shows argmax IDs, blank tokens, and whether a frame contributes
after adjacent-repeat collapse. The final text is decoded with production
`BestPath` and checked against direct decoding of the surviving IDs. Predicted
IDs come from actual model scores, not re-encoding decoded prediction text.

The final cell reads the existing prediction JSON at the loaded checkpoint
epoch and same validation index, verifies validation-label order, and displays
its stored text separately. Existing JSONs contain decoded strings and cannot
recover original logits or frame IDs. Fresh single-record CPU inference can
differ from historical batched/mixed-precision results; this is explicitly
labelled and does not replace experiment scores. The default Bigram WD fold-0
sample showed such a difference, so exact saved-text reproduction is not
claimed. No aggregate recognition result is recalculated by this notebook.

Validation: all five cells executed with outputs retained inline. Actual
checkpoint inference, target-token reconstruction, CTC decoding and stored
prediction lookup passed for all six method/distribution combinations at
fold 0. Also tested validation index 1 with the Bigram best-WER checkpoint.
Default Bigram best-CER checkpoint is epoch 206. No training was launched and
no checkpoint, dataset, tokenizer artifact or original result was modified.

## 2026-10-18 — Matched linguistic BPE/Unigram controls prepared

Prepared and froze two IAM text-only controls for the existing handwriting
BPE/Unigram experiments. These use the same custom training functions with
`handwriting_aware=False`, rather than original TVA's Hugging Face trainers.
Original TVA `bpe`/`unigram` keys and `tva/tokenizers.py` remain unchanged.

### Matched construction and inference

- Both sides use exactly the same ordered 5,694 IAM training lines, including
  repeated transcriptions. Verified line IDs and text against the bundled
  handwriting training corpus. Linguistic fitting reads only authenticated IAM
  labels/selection, with no connectivity evidence or ED labels.
- The text controls count letter spans of length 2–6 with at least 20 text
  occurrences. Their pool has 3,325 candidates; the connectivity-filtered pool
  has 303. The intentional difference is text-based versus handwriting-based
  candidate evidence, merge counts and Unigram initialization.
- BPE learns 145 merges. Unigram uses eight EM iterations per stage, a seed
  multiplier of four, shrink factor 0.75 and the identical pruning procedure.
  The same seed-cap rule starts Unigram with 580 text candidates versus 303
  handwriting candidates, reflecting the different eligible pools.
- Each ED tokenizer has 145 pieces + 78 declared characters + blank = 224
  classes. The IAM-to-ED projection removes `#`, `&`, `*` and adds `%`, `=`.
  Unigram retains learned IAM scores without renormalization and gives added
  forced singleton symbols zero score, matching the handwriting projection.
- Both families now inherit the identical segmentation/encode/decode functions
  from `tva/subword_tokenizers.py`: ordered BPE merges or maximum-score Unigram
  Viterbi, preserving NFC, spaces and punctuation. Verified extracted methods
  are AST-identical to the pre-refactor handwriting methods.
- IAM models are pinned by SHA-256; ED adapters are reconstructed exactly on
  load. Frozen output preflight prevents partial overwrite of differing files.
  Separate training reports record source, candidate and implementation hashes.

### Frozen artifacts

| Algorithm | Native IAM SHA-256 | ED adapter SHA-256 | Pieces shared with handwriting |
| --- | --- | --- | ---: |
| bpe | `b378e1e93b86d3483f15d5bbe5865c31c9581112f75ded56f45589f130b6c1d3` | `c757f01c98f9756b190cc82140a3d454b11fe78bcb707a8924ca72634fba16ea` | 59/145 |
| unigram | `cce6b18818a71b43d74c98e5e2ae334698b8c491c704539aed04e8a02edba0b3` | `b475f4d8fde5320eba2a0b302c97dfc4efbc0f7246f375a35ff4298062776cab` | 50/145 |

The ready ED files live at
`artifacts/tokenizers/ed/linguistic/ed_iam_linguistic_{bpe,unigram}_v1.json`;
corresponding native models are in `source/`, with `.training.json` reports and
one combined `.audit.json` beside the adapters. The existing simple
`train_ed_tokenizers.ipynb` has two added class/import/train sections.
The complete notebook executed successfully, including a second byte-identical
text fit and exact reproduction of the prior handwriting artifacts.

### Recognition commands (manual, fold 0)

```bash
python main.py -c configs/thesis/ed/bpe_linguistic_wd.yaml
python main.py -c configs/thesis/ed/bpe_linguistic_wi.yaml
python main.py -c configs/thesis/ed/unigram_linguistic_wd.yaml
python main.py -c configs/thesis/ed/unigram_linguistic_wi.yaml
```

The four configs match their respective handwriting configs in every field
except tokenizer key, tokenizer artifact path and output directory. Models use
224 output classes, batch 32, seed 42 and 300 epochs. Both distributions use
the same frozen tokenizer. All five fold inputs/outputs pass CV launch preflight.
No recognition training was started.

### Validation

Full unittest suite: 99 tests completed successfully (92 passed, seven optional
skips). New checks cover shared runtime identity, CTC IDs, sentence/symbol
round-trips, native segmentation parity, config matching, source/adapter
corruption and immutable output preflight. Each tokenizer round-trips all
5,100 ED WD/WI label encodings and all 5,612 common-alphabet IAM lines. Eight
real ED train/validation CPU batches (both methods and distributions) produced
finite 224-class outputs and CTC loss using the production architectures.
The combined compatibility audit reads ED labels only after vocabulary fitting.

All pre-existing handwriting artifacts/reports, handwriting training/evidence
source and original TVA tokenizers retain their exact bytes. No existing
recognition runs were changed; no handwriting retraining is required. Preserved
unrelated workspace/editor and inspection-notebook changes. No commit or push
was performed for this preparation.

## 2026-10-19 — Linguistic subword recognition uses extracted ED files

Corrected the four new `bpe_linguistic_{wd,wi}.yaml` and
`unigram_linguistic_{wd,wi}.yaml` configs to use `dataset_format: json-directory`
and `dir_dataset: data/tva/ed/gold_wd` or `gold_wi`. They previously inherited
the older handwriting configs' ZIP loader, despite verified extracted copies
being available since 2026-10-17. No ZIP path or `TVA_ED_DATASET_DIR` override
is needed for these four linguistic recognition runs. Training settings,
tokenizers, folds and result directories are unchanged.

Verified extracted train/validation annotation files are byte-identical to
archive members. Across both tokenizers, both distributions, all five folds,
both partitions and cached/noncached modes, 160 representative comparisons
matched raw sensor arrays, target token IDs and processed tensors exactly.
The extracted loader also worked with an intentionally nonexistent ZIP override.
All four five-fold launch inputs pass preflight; six focused regression tests
passed. Updated the config comparison to allow the equivalent data-container
settings while retaining strict matching of recognition hyperparameters.
No recognition training was launched, and no completed runs were changed.


## ED dataset compatibility audit — pre-training

### Scope and dataset identity

- Audit date: 2026-09-21
- Source supplied by supervisor:
  `/mnt/c/Users/Ali/Downloads/ed-dataset/`
- `gold_wd.zip` SHA-256:
  `edaf78b0f422f719bbb13153249a5a6667a814d6f5a8d7d0d2ba02535ae55a3e`
- `gold_wi.zip` SHA-256:
  `0ba1b8e5d53c7208bbdc4a43cfb701ed6a1d27be382a23ba0aaade8cb3283304`
- No training code or dataset file was changed during this audit.

Both archives describe the same 2,550 sentence recordings from 102 writers,
with 501 unique labels. Each sample is a seven-channel IMU sequence resampled
to 100 Hz; labels range from 10 to 63 characters and average 41.60 characters.
The task alphabet contains 78 characters: space, 52 ASCII letters, ten digits,
and 15 punctuation/symbol characters. This is therefore a sentence-level,
seven-channel task, not a drop-in replacement for the 13-channel,
word-level OnHW-Words500 experiment.

The supplied five-fold splits are structurally complete: every fold has zero
sample-ID overlap between train and validation and their union contains all
2,550 samples. In WD, all or nearly all writers occur in both sides while
validation labels are disjoint from training labels. Validation fold sizes are
503, 511, 514, 531, and 491. In WI, train and validation writer sets are
disjoint; validation fold sizes are 525, 525, 500, 500, and 500. Repeated
prompts cause substantial train/validation label overlap in WI, which is a
property of the supplied split and must be reported when interpreting transfer
results.

### Supervisor-directed tokenizer scope

The supervisor requested that the initial ED evaluation use English
handwriting tokenizers, not the combined IAM+READ tokenizer. Consequently, the
frozen 419-class OnHW IAM+READ adapter is out of scope for this first ED
experiment. It also cannot encode any raw ED label because it lacks spaces,
digits, and punctuation.

DTLR commit `d2f4631c5adbc0a721e01f3bb2e179b877934976` froze the
generic IAM-only source artifact at
`/home/artellisys/DTLR/poc/frozen/iam-english-handwriting-bigram-v1.json`.
Its SHA-256 is
`2fbb81479211454d8ad028d8af76eb26e76b75b80408a1a1e1f4efa15ab26a92`.
It contains CTC blank ID 0, 76 singleton characters, and 145 IAM-derived
handwriting bigrams, for 222 classes. The source artifact was reconstructed
byte-identically from the prior demonstration model and passed all 43 DTLR
tests. Its complete vocabulary audit also passed without emitting blank.

The frozen source records IAM train as its sole evidence source: 5,694 lines,
160,536 pair observations, and 1,259 scored pairs using `dominant-core-v3`.
The score evidence SHA-256 is
`45c86a9f703ebc3684563ec2a840e7c34241aa76e84d692be46cf11bfec27055`,
the evidence-manifest SHA-256 is
`82cb95a14e71ab5b70c868ca1676b3f628552fabac395fbd30039fc7798bf190`,
and the reconstructed source-model SHA-256 is
`36db922860cbd501a6c5a1297dbf7d998abdbe1a337513acb00b44e74fbd9334`.
It explicitly assigns downstream task-alphabet and segmentation decisions to
the consumer repository.

The selection thresholds remain a scientific limitation: at least 20 exact
alignment observations and connected rate at least 0.5 were provisional
demonstration settings. They are frozen before downstream evaluation for
reproducibility and leakage control, but are not claimed to be statistically
optimal or held-out validated.

The IAM-only model covers nearly all of the ED alphabet but lacks `%`, `(`,
and `=`. Those characters occur 416, 414, and 429 times respectively and make
906 of the 2,550 raw labels unencodable. IAM's `*` singleton does not occur in
ED. Silently deleting unsupported symbols or evaluating only the encodable
subset would change the task and bias the result.

The leakage-safe TVA adapter was frozen on 2026-09-21. It keeps all 145
IAM-derived bigrams and their score rows byte-for-byte at the JSON-value level,
then projects only the singleton layer to the declared 78-character ED task
alphabet. It has 224 output classes: blank ID 0, 78 singletons, and 145
bigrams. The pinned source is
`artifacts/tokenizers/source/iam-english-handwriting-bigram-v1.json`; the
canonical adapter is
`artifacts/tokenizers/ed_iam_handwriting_bigram_greedy_v1.json`, with
SHA-256
`d79062a252ac1ce05e1a309dab9dd439ee06a06e497024cc9321ecce401e40b7`.
Construction excludes IAM-only `*` and adds ED-only `%`, `(`, and `=` as
single-character fallbacks. No ED label value, label frequency, or recognition
result selects, ranks, or removes a handwriting bigram.

The repository boundary is explicit: DTLR constructs and freezes the generic
IAM-only English handwriting vocabulary using IAM training evidence only. It
must not read ED annotations or create an ED-specific vocabulary. TVA owns
the downstream ED task adapter, whose only task-specific construction input
is the predeclared 78-character `categories` schema. Complete ED labels may
be read only after the adapter is frozen, for encode/decode compatibility
auditing and recognizer training/evaluation—not for handwriting-token
selection, ranking, thresholds, or segmentation-policy tuning.

### Segmentation-policy audit

DTLR's IAM-only tokenizer does not use TVA's legacy greedy encoder. It uses a
maximum-total-utility dynamic program: for overlapping eligible pairs, it
chooses the non-overlapping set with the greatest sum of IAM handwriting
connectivity scores. TVA's legacy Bigram encoder instead scans left to right
and immediately consumes any available pair, without considering its score.

Applying both policies to all 2,550 ED labels with the same 145 IAM bigrams
produces different token identities for 1,778 samples (69.73%) and 350 of the
501 unique labels (69.86%). Both policies produce 85,153 target tokens in
total, so this difference changes which bigrams are learned rather than the
aggregate target length. For example, in `short`, DP selects `or`, whereas
greedy consumes `ho` first.

Therefore, switching the IAM tokenizer to greedy defines a new derived
segmentation variant, not simply loading the original DTLR model unchanged.
Greedy left-to-right was frozen as the ED primary policy on 2026-09-21 for
compatibility with established TVA Bigram behavior. It is exposed under the
separate tokenizer key `handwriting_bigram_greedy`; the existing
`handwriting_bigram` DP runtime and all completed OnHW experiments remain
unchanged. The matched ED comparator must also use greedy segmentation. DP may
be evaluated later only as an explicitly named ablation applied to both
vocabularies.

After the adapter bytes were frozen, `audit_ed_handwriting_bigram.py`
authenticated both source archives and encoded every canonical annotation in
both packages. The audit checked 2,550 records per archive (5,100 encodings),
170,306 total emitted target tokens, zero blank IDs, zero reconstruction
failures, identical WD/WI record-label mappings, and exact declared-alphabet
agreement. This is a compatibility result, not recognition evidence. The
focused regression suite passed 21 applicable tests; two unrelated optional
external-reference tests were skipped.

### Matched IAM-text linguistic comparator

The matched linguistic comparator was frozen on 2026-09-21 before ED model
training. Its vocabulary evidence comes only from the same complete 5,694-line
IAM training split used by the handwriting pipeline. The authenticated IAM
`labels.pkl` SHA-256 is
`5ac34ad37ba0b125308fe1a2bc97095985e25dfa76495628c3bb3895c0b446ab`;
the complete-train selection-manifest SHA-256 is
`7893dfba4febe6df99cf0bdb0c74fabe7b736d2a6af05033d8638b90455bc1c2`.
No IAM validation/test text and no ED label were used to select pairs.

The separate builder is required by this comparison policy, not because TVA
lacked greedy Bigram encoding. TVA's original `BigramTokenizer.train()` learns
a fold-specific vocabulary directly from the recognition dataset's
`train.json`, collapses labels to distinct word types, and saves only the token
mappings. Applying it to ED would create an in-domain, ED-training-label
baseline. That would not be validation leakage when implemented separately per
fold, but it would answer a different question and would not match the external
IAM evidence source used by the handwriting condition. The ED comparator
therefore uses a deterministic IAM-only builder, is frozen once for all WD/WI
folds, applies explicit lexical tie-breaking, and records source hashes and
leakage declarations. The additional metadata and artifact authentication do
not affect model predictions; the selected bigram inventory and resulting
target segmentation can affect training and recognition.

After NFC normalization, the builder counts every case-sensitive adjacent
ASCII-letter pair occurrence within each IAM training line. It found 861
candidate pairs and 153,350 eligible occurrences. Pairs are ranked by
descending occurrence count with lexical token tie-breaking, and the first 145
are retained to match the handwriting vocabulary. The last selected pair is
`bu` with count 273; the first excluded pair is `tu` with count 270, so the
selection boundary is not tied. The frozen evidence file is
`artifacts/tokenizers/source/iam-train-letter-bigram-counts-v1.json`, SHA-256
`7808d5d7b58354be982b042c8f60db4d63bf2ee12aa03cbeca6c3fe628cd1ebb`.

The canonical comparator is
`artifacts/tokenizers/ed_iam_linguistic_bigram_greedy_v1.json`,
SHA-256
`1da363e43fe9d300ece7ad5e3183d84a15fab4bdc6d5b2239b450c222b175abd`.
It uses the identical blank ID, ordered 78-character singleton layer,
145-bigram count, 224-class output size, NFC normalization, and greedy
left-to-right segmentation as the handwriting condition. Pair utilities are
normalized IAM counts retained for audit metadata; greedy segmentation does
not consult them. The two vocabularies share 72 bigrams and differ in 73 pairs
per condition.

The post-freeze compatibility audit encoded all 2,550 canonical ED labels in
both archives. The linguistic comparator emitted 79,078 target tokens per
archive, with zero blank IDs and zero round-trip failures. The handwriting
condition emits 85,153 per archive, so the linguistic vocabulary shortens the
ED targets by 6,075 tokens (7.13%). This is an intrinsic consequence of the
different frozen pair memberships—not a segmentation-policy difference—but it
must be considered when interpreting recognition results.

Accordingly, the reported ED comparison supports only the narrow claim
"IAM handwriting evidence versus IAM training-text frequency at matched size
and greedy policy." It does not establish superiority over a linguistic
tokenizer optimized directly from each ED training fold. Such an ED-trained
linguistic tokenizer is a valid additional baseline and could produce different
CER/WER, but it must be named and reported as a separate condition rather than
silently replacing the frozen IAM-matched control.

The complete TVA regression suite passed after integration: 40 tests ran, 38
passed, and two unrelated optional external-reference checks were skipped.

One provenance anomaly should be retained in the record: `gold_wd/build.log`
mentions a `gold_wi/meta.json` save path even though the archive's split
metadata correctly says `writer_dependent`. The fold contents themselves pass
the structural WD checks above.

### ED ZIP loader and matched pipeline smoke validation

- Date completed: 2026-09-21
- Scope: fold 0, eight training and four validation samples per condition
- Conditions: handwriting/linguistic Bigram × WD/WI
- Architecture: diagnostic BLConv-S + BiLSTM-S + CTC
- Input: archive-provided seven channels at 100 Hz
- Output: 224 classes including blank ID 0
- Device: CPU
- Epochs: one
- Augmentation: disabled
- Result: all four conditions completed training, validation, decoding, metric
  calculation, and resumable checkpoint saving.

`EdZipDataset` authenticates the WD/WI source archive SHA-256 before use and
streams semicolon-delimited float32 sequences directly from the ZIP. It checks
the declared distribution, five-fold structure, 100 Hz rate, seven-channel
shape, complete member paths, 78-character alphabet, finite signal values, and
fold index. The source archives remain untouched and need not be extracted.
The standard TVA per-sample, per-channel normalization is then applied. The
loader does not resample or select channels because the archive already
contains the declared seven 100 Hz channels.

All saved decoder heads have shape `(224, 128)`. The one-epoch CER and WER are
1.0 in every condition, which is expected for this tiny diagnostic run and is
not recognition evidence.

| Condition | Latest checkpoint SHA-256 |
| --- | --- |
| Handwriting WD | `b4a69b58f769de17c8b639b6320b62307d2decac59badc480b99ea23fa114397` |
| Linguistic WD | `7339cc0f8c151119de718c245004770997a65b50daee4a132475b5b2e80a9ba7` |
| Handwriting WI | `8f7eaca9df7341a31f478271d081b973a78dd6981931c5cac2afcc4f254bf7b1` |
| Linguistic WI | `b3a54dab2c5e1953849bb399364bdcd1de185824b8f2fb9679f54c874c2dc284` |

The committed smoke configurations use the portable directory
`data/tva/ed`. On the current machine they were executed by setting
`TVA_ED_DATASET_DIR=/mnt/c/Users/Ali/Downloads/ed-dataset`, so no
machine-specific source path is stored in configuration files.

After loader integration, the complete TVA suite ran 46 tests: 44 passed and
two unrelated optional external-reference checks were skipped.

### ED fold-0 production configuration freeze

- Date frozen: 2026-09-23
- Conditions: handwriting/linguistic Bigram × WD/WI
- Architecture: BLConv-B + BiLSTM-B + CTC
- Input/output: seven 100 Hz channels; 224 classes including blank ID 0
- Training: 300 epochs, 30-epoch warmup, AdamW, learning rate 0.001,
  augmentation enabled, seed 42, batch size 64
- Evaluation/checkpoints: validation every epoch; resumable latest and
  best-CER/best-WER checkpoints; numbered checkpoint every 25 epochs

The four production configurations are under `configs/thesis/ed/` and are
matched in every non-condition field. All runs must start from scratch. The
ED signals are substantially longer than OnHW word signals: the archive
reports a mean of 2,137.65 samples, median 2,055, minimum 393, and maximum
7,314. Fold 0 contains 2,047 WD or 2,025 WI training recordings and 503 WD or
525 WI validation recordings. Batch size 8 was the conservative RTX 4060
timing setting; before production it was superseded by batch size 64 after the
A6000 systems benchmark below. The base YAML files retain that batch-64 A6000
setting. D022 later selected a separate batch-32 laptop protocol for the actual
five-fold matrix after all four fold-0 runs completed consistently at batch 32.

Before a production run, execute
`configs/thesis/ed/timing_bigram_handwriting_wd.yaml`. It differs from the
handwriting-WD production configuration only in running one epoch, using a
development result directory, a one-epoch warmup, and disabling numbered
milestone saves. It consumes the complete fold, so its training and validation
times can estimate the production budget. Its CER/WER and checkpoint are not
thesis recognition evidence and must not be reused for initialization.

The post-freeze regression suite ran 49 tests: 47 passed and the same two
optional external-reference checks were skipped.

### ED character baseline — WD fold 0 protocol

The character baseline is the reference condition for measuring whether either
Bigram vocabulary improves recognition. Its vocabulary is fixed directly from
the declared ED alphabet: blank ID 0 followed by 78 characters, for a 79-class
CTC output head. It contains no learned bigrams and reads no label frequencies,
so tokenizer construction cannot leak validation-label statistics.

The fold-0 configuration is `configs/thesis/ed/character_wd.yaml`. It matches
the actual batch-32 Bigram study in architecture (BLConv-B + BiLSTM-B), seven
input channels, WD fold 0, augmentation, seed 42, learning rate 0.001, and the
300-epoch schedule with 30 warmup epochs. Training starts from scratch and
writes to `results/thesis/ed/character_wd/0/`. This condition changes only the
token vocabulary and corresponding output-head width; it must not initialize
from a Bigram checkpoint.

The run completed on 2026-09-25 through epoch 299. Its independently best
validation CER was 0.158331 (15.83%) at epoch 241, and its independently best
validation WER was 0.546480 (54.65%) at epoch 199. The best-CER checkpoint has
SHA-256 `de86cac7b3c89966344d62bb8b1dc6d12b31df4bc5da3712ba3949543613d122`;
the best-WER checkpoint has SHA-256
`df8e3a2d5c52314bc2367fd3392a46d4ab3545c2c1c34e45280079aa1569011d`.

| ED WD fold-0 condition | Best CER | Best WER |
| --- | ---: | ---: |
| Character | **15.83%** | **54.65%** |
| IAM handwriting-aware Bigram | 24.27% | 64.80% |
| IAM linguistic Bigram | 32.20% | 71.17% |

On fold 0, character improves over handwriting-aware Bigram by 8.44 absolute
CER points (34.76% relative) and 10.16 WER points (15.67% relative). It
improves over linguistic Bigram by 16.37 CER points (50.83% relative) and
16.52 WER points (23.22% relative). This is strong fold-0 evidence that the
larger 224-class Bigram output space does not help this ED condition, despite
the handwriting-aware vocabulary remaining better than the linguistic Bigram
control. A final tokenizer conclusion requires the character baseline on all
five WD folds; this single-fold comparison is not a five-fold aggregate.

### ED character baseline — WI fold 0 protocol

The matched writer-independent character run uses
`configs/thesis/ed/character_wi.yaml`. It changes the distribution to WI and
writes to `results/thesis/ed/character_wi/0/`; all other scientific settings
match the WD character run and the completed batch-32 WI Bigram fold-0 pair.
The vocabulary remains blank ID 0 plus the fixed 78-character ED alphabet, for
a 79-class output head.

The run completed on 2026-09-25 through epoch 299. Its independently best
validation CER was 0.137717 (13.77%) at epoch 276, and its independently best
validation WER was 0.423058 (42.31%) at epoch 285. The best-CER checkpoint has
SHA-256 `d8831121878ab80f6639a9eee8e9b0a2d26a337293e75b9205324eb64698c548`;
the best-WER checkpoint has SHA-256
`6fd88eac1f4274b41904e628cf7b797f2c0aecb92627f2aee1995aa4486d68fa`.

| ED WI fold-0 condition | Best CER | Best WER |
| --- | ---: | ---: |
| Character | **13.77%** | **42.31%** |
| IAM handwriting-aware Bigram | 16.42% | 44.84% |
| IAM linguistic Bigram | 18.60% | 47.49% |

On fold 0, character improves over handwriting-aware Bigram by 2.65 absolute
CER points (16.13% relative) and 2.53 WER points (5.65% relative). It improves
over linguistic Bigram by 4.82 CER points (25.94% relative) and 5.19 WER points
(10.92% relative). Character therefore leads both Bigram systems on both WD
and WI fold 0. The WI margin over handwriting-aware Bigram is smaller than the
WD margin, and no five-fold character conclusion should be drawn until the
remaining folds are complete.

### ED full-architecture CUDA timing result

- Date: 2026-09-23
- Config: `configs/thesis/ed/timing_bigram_handwriting_wd.yaml`
- Hardware: NVIDIA GeForce RTX 4060 Laptop GPU
- Scope: complete WD fold 0; 2,047 train and 503 validation recordings
- Effective batches: 256 train and 63 validation at batch size 8
- Runtime: 82 seconds training and 4 seconds validation
- Startup caching: approximately 16 seconds total for validation and training
- CUDA mode: automatic mixed precision enabled
- Outcome: completed without a CUDA out-of-memory error
- Peak VRAM: not recorded
- Diagnostic checkpoint SHA-256:
  `c12625f50404673ccce98c514e782a841a37463894c18fcf293e521aeef47a53`

The one-epoch CER and WER were both 1.0, as expected for an untrained
sentence-level recognizer. They are not recognition evidence. The timing
checkpoint must not initialize any production model.

At the observed 86 seconds per train-plus-validation epoch, one 300-epoch run
is approximately 7 hours 10 minutes, excluding one-time caching and backup
overhead. The four fold-0 conditions would take roughly 28 hours 40 minutes if
run sequentially on the same RTX 4060. This is a planning estimate, not an
A6000 benchmark.

### RTX 4060 batch-32 fallback timing

- Date: 2026-09-23
- Hardware: NVIDIA GeForce RTX 4060 Laptop GPU
- Scope: complete WD fold 0; 2,047 train and 503 validation recordings
- Effective batches: 64 train and 16 validation
- Runtime: 26 seconds training and 2 seconds validation
- Observed GPU memory: maximum 5,211 MiB
- CUDA mode: automatic mixed precision enabled
- Outcome: completed without an out-of-memory error

Batch 32 is a practical laptop fallback and projects to about 2 hours 20
minutes for 300 train-plus-validation epochs, excluding caching and checkpoint
overhead. It produces 64 optimizer updates per WD fold-0 epoch, versus 32 for
the frozen A6000 batch-64 protocol. Consequently, a laptop batch-32 result may
be compared only with conditions trained using the same batch-32 protocol. It
must not be combined as fold 0 with batch-64 folds 1--4 in a five-fold summary;
such a final batch-64 matrix requires rerunning fold 0 at batch 64. The
one-epoch diagnostic metrics are not recognition evidence.

### ED handwriting-aware Bigram — WD fold 0, batch 32

- Completed: 2026-09-24
- Code commit: `9761142e491dc631c2411763fae3677edbfa861a`
- Hardware: NVIDIA GeForce RTX 4060 Laptop GPU
- Tokenizer: frozen IAM handwriting-aware Bigram artifact, greedy left-to-right
  segmentation
- Data: ED WD fold 0; no ED labels were used to select bigrams
- Training: 300 epochs, batch 32, seed 42, CUDA mixed precision
- Wall-clock interval including initial caching: approximately 1 hour 9 minutes
  25 seconds
- Best validation CER: 0.2427056328 at epoch 206
- Best validation WER: 0.6480386889 at epoch 245
- Mean validation reference length: 42.176938 characters
- Best-CER checkpoint SHA-256:
  `35a1f5ce12362bfbb9e2e50ccba249b5e09d517f974b667dcf5cfccf25c4db7b`
- Best-WER checkpoint SHA-256:
  `83f583c05d13d8b1972b880e58311294df35eab332fc623e24a2ccd26e07f993`
- Final resumable checkpoint SHA-256:
  `8d93f9f463d1e8d6e044abfa6dc8f052b1a5b5cb1b1c043d043e48aa93c11bcd`

The final epoch CER was 0.2484091 and WER was 0.6552929, both slightly worse
than their respective best values. This shows why checkpoint selection must be
metric-specific: `best_cer.pth` and `best_wer.pth` represent different epochs,
and `latest.pth` is not the reported optimum. This is the first half of the
controlled WD fold-0 comparison. No tokenizer conclusion is valid until the
matched IAM linguistic-Bigram condition is trained with the same batch size,
fold, seed, architecture, and schedule. Because this run used batch 32, it is
not interchangeable with a batch-64 fold in the planned A6000 five-fold matrix.

### ED linguistic Bigram — WD fold 0, batch 32

- Completed: 2026-09-24
- Code commit: `9761142e491dc631c2411763fae3677edbfa861a`
- Hardware: NVIDIA GeForce RTX 4060 Laptop GPU
- Tokenizer: frozen IAM linguistic-frequency Bigram artifact, greedy
  left-to-right segmentation
- Data: ED WD fold 0; no ED labels were used to select bigrams
- Training: 300 epochs, batch 32, seed 42, CUDA mixed precision
- Wall-clock interval including initial caching: approximately 1 hour 9 minutes
  36 seconds
- Best validation CER: 0.3219891586 at epoch 203
- Best validation WER: 0.7117141322 at epoch 270
- Mean validation reference length: 42.176938 characters
- Best-CER checkpoint SHA-256:
  `6a3270ac9e7b3733a941a6e9177d51b90a7f266282123e2b3594ea8d0dd8bc53`
- Best-WER checkpoint SHA-256:
  `35d1f0dd9fef8677822407e83c62e1481c915b70bea63799612cdbde1ce99c7f`
- Final resumable checkpoint SHA-256:
  `c2cf32c732097546bca16406bcc79cd620189e056ea24462c845fb8419b49d3b`

Under this matched WD fold-0 protocol, the handwriting-aware tokenizer reduced
CER from 0.3219891586 to 0.2427056328: an absolute reduction of 0.0792835258,
or 7.93 percentage points and 24.62% relative. It reduced WER from
0.7117141322 to 0.6480386889: an absolute reduction of 0.0636754433, or 6.37
percentage points and 8.95% relative. Mean Levenshtein distance decreased by
3.343936 characters per validation sentence. The result supports the
handwriting-aware hypothesis on this one WD fold, but does not establish
five-fold generalization or statistical significance. Both conditions used a
single seed and metric-specific best epochs. The batch-32 comparison also
remains separate from the frozen batch-64 A6000 matrix.

### ED handwriting-aware Bigram — WI fold 0, batch 32

- Completed: 2026-09-24
- Code commit: `9761142e491dc631c2411763fae3677edbfa861a`
- Hardware: NVIDIA GeForce RTX 4060 Laptop GPU
- Tokenizer: frozen IAM handwriting-aware Bigram artifact, greedy left-to-right
  segmentation
- Data: ED WI fold 0; no ED labels were used to select bigrams
- Training: 300 epochs, batch 32, seed 42, CUDA mixed precision
- Runtime including initial caching: approximately 1 hour 11 minutes 7 seconds
- Best validation CER: 0.1642117744 at epoch 264
- Best validation WER: 0.4483709273 at epoch 265
- Best-CER checkpoint SHA-256:
  `bc22bedd7636193c661f55515cdd4d54dbd5b6824bfe2415f939449e9e12bdc5`
- Best-WER checkpoint SHA-256:
  `2cd1c3c0d05e13194c823de2587b9a64083794d001f0e407f95e8c196b22eeaf`

### ED linguistic Bigram — WI fold 0, batch 32

- Completed: 2026-09-24
- Code commit: `9761142e491dc631c2411763fae3677edbfa861a`
- Hardware: NVIDIA GeForce RTX 4060 Laptop GPU
- Tokenizer: frozen IAM linguistic-frequency Bigram artifact, greedy
  left-to-right segmentation
- Data: ED WI fold 0; no ED labels were used to select bigrams
- Training: 300 epochs, batch 32, seed 42, CUDA mixed precision
- Runtime including initial caching: approximately 1 hour 10 minutes 38 seconds
- Best validation CER: 0.1859637922 at epoch 262
- Best validation WER: 0.4749373434 at epoch 262
- Best-CER and best-WER checkpoint SHA-256 (the same epoch and bytes):
  `25ccf0c05377e0f2157c589874646716162ae72e7fb07c77b8ea69151e708365`
- Final resumable checkpoint SHA-256:
  `24819bd58fffa6c0dd7e067cd9fac5d18a6bba8bedb543835c8a4f3717276baa`

Under the matched WI fold-0 protocol, handwriting-aware Bigram reduced CER by
0.0217520179, or 2.18 percentage points and 11.70% relative, and reduced WER
by 0.0265664160, or 2.66 points and 5.59% relative. Mean Levenshtein distance
decreased by 0.908571 characters per validation sentence. Handwriting-aware
Bigram therefore outperformed the linguistic control on both WD and WI fold 0,
although effect size was larger on WD. This agreement across two distributions
is promising, but a single fold and seed do not establish generalization or
statistical significance. These batch-32 results must remain separate from a
batch-64 five-fold aggregate.

### ED five-fold laptop protocol and launcher

The final ED matrix is frozen at physical batch size 32 on the RTX 4060
laptop. The four completed fold-0 conditions are retained; the remaining
matrix comprises handwriting-aware and linguistic Bigram under WD and WI for
folds 1--4, or 16 sequential runs. This choice avoids mixing batch protocols
and supersedes the provisional A6000 batch-64 deployment plan for this matrix.
The A6000 timings remain valid systems evidence but are not recognition runs.

`run_ed_matrix.py` makes the effective protocol explicit without changing the
four batch-64 base templates. It overrides only `idx_fold` and `size_batch`,
defaults to batch 32 and folds 1--4, validates the frozen training invariants,
checks all 16 target directories before launching anything, and refuses to
overwrite any non-empty result directory. Each `main.py` run saves its actual
effective YAML in its result directory. Preview the complete plan with:

```bash
python run_ed_matrix.py --dry-run
```

After setting `TVA_ED_DATASET_DIR`, start the sequential matrix with:

```bash
MPLBACKEND=Agg python run_ed_matrix.py
```

The launcher stops on the first nonzero training exit and leaves all existing
outputs intact. Continue only with explicitly selected untouched folds and
conditions after diagnosing and documenting a failure. At the observed fold-0
runtime of about 69--71 minutes, the 16 remaining runs require roughly 18--19
hours sequentially, excluding interruption and backup overhead.

### ED WD five-fold comparison completed

- Completed: 2026-09-25
- Code for folds 1--4: commit `1047487` (`Add safe ED five-fold launcher`)
- Protocol: ED WD, folds 0--4, batch 32, seed 42, 300 epochs,
  BLConv-B + BiLSTM-B + CTC, CUDA mixed precision, and greedy left-to-right
  segmentation
- Controlled variable: the frozen IAM bigram-selection source
  (handwriting-aware evidence versus linguistic frequency)
- Result directories: `results/thesis/ed/handwriting_wd/{0..4}/` and
  `results/thesis/ed/linguistic_wd/{0..4}/`

Every run reached epoch 299 and retained `latest.pth`, `best_cer.pth`, and
`best_wer.pth`. The values below are the independently best validation metrics;
CER and WER can therefore come from different epochs and checkpoints.

| Fold | Handwriting CER (epoch) | Linguistic CER (epoch) | CER reduction | Handwriting WER (epoch) | Linguistic WER (epoch) | WER reduction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 24.27% (206) | 32.20% (203) | 7.93 pp | 64.80% (245) | 71.17% (270) | 6.37 pp |
| 1 | 23.04% (202) | 27.35% (220) | 4.31 pp | 62.22% (272) | 65.69% (205) | 3.46 pp |
| 2 | 23.45% (257) | 27.80% (225) | 4.35 pp | 61.88% (187) | 65.38% (225) | 3.50 pp |
| 3 | 25.82% (234) | 32.47% (165) | 6.65 pp | 66.41% (244) | 70.99% (248) | 4.59 pp |
| 4 | 24.05% (251) | 30.39% (268) | 6.33 pp | 65.99% (254) | 69.57% (276) | 3.59 pp |
| **Unweighted mean ± sample SD** | **24.13 ± 1.06%** | **30.04 ± 2.39%** | **5.91 pp** | **64.26 ± 2.10%** | **68.56 ± 2.84%** | **4.30 pp** |

On the unweighted five-fold mean, handwriting-aware bigrams reduce CER by
5.91 percentage points (19.69% relative) and WER by 4.30 points (6.27%
relative) compared with the matched linguistic bigrams. The direction is
consistent in every fold for both metrics. This is substantially stronger
evidence than the earlier fold-0 observation, but it is still one seed and is
specific to ED's writer-dependent split. The corresponding five-fold WI
comparison remains necessary before drawing a writer-independent conclusion.

The linguistic fold-2 process was killed by the host OOM handler after epoch
208 while another memory-intensive process overlapped it. It was resumed from
that run's `latest.pth` with the saved effective configuration and completed
through epoch 299. The other WD runs completed without a recorded training-log
error.

| Condition / fold | Best-CER checkpoint SHA-256 | Best-WER checkpoint SHA-256 |
| --- | --- | --- |
| Handwriting 0 | `35a1f5ce12362bfbb9e2e50ccba249b5e09d517f974b667dcf5cfccf25c4db7b` | `83f583c05d13d8b1972b880e58311294df35eab332fc623e24a2ccd26e07f993` |
| Handwriting 1 | `d051dfd553c3e46891dd2328c88e255f3ebd73174531e7ac8b566b4407933834` | `8a75c045ce51f28f2deb388f3921597afa44b41edbfa28f900ac4130d6aa25ca` |
| Handwriting 2 | `649bcb2cc917f4de816c3c8d500989a05a389c813f90722bb9726bfc27b3f6b1` | `fa7fa42cc6276c1f6377d71e3ef0c720d59450f528a76e10587e6dc5a58dcb5b` |
| Handwriting 3 | `5e7181e8eaabef25e8b00f8ef21e3eef1739c898f2f84452b4eca6b593542345` | `a9edaa61291ba7b2e7bb7ec571188c95c5acbca142ec718bc01c15102c529699` |
| Handwriting 4 | `8e64ebe165b538a9fc12cfdc897313fe6c2a6525b6242cca8039d8f1935e88ee` | `577d60901aa460eb8c07b06ae86d50ced16912fe7060a9ac3c553afaa9ef0571` |
| Linguistic 0 | `6a3270ac9e7b3733a941a6e9177d51b90a7f266282123e2b3594ea8d0dd8bc53` | `35d1f0dd9fef8677822407e83c62e1481c915b70bea63799612cdbde1ce99c7f` |
| Linguistic 1 | `daa6b062cdbd16e7d06f55d65b95f59924d62ab21ede63572216055cafb2a312` | `b33ba6f0d2a1fe97382f4f76cbcde150bd26d22053e980702b4f25a5cc2066bb` |
| Linguistic 2 | `0153de2d843a785d8c194983df0c2965ea93b6387b62b98fe1d07f04bef35f58` | `0153de2d843a785d8c194983df0c2965ea93b6387b62b98fe1d07f04bef35f58` |
| Linguistic 3 | `578c905d84ef465ec28d5fd66af55e7bda48fa26b384483615fb3636082eb216` | `15954a74b00ad39a3bb37b3815a77deef7f6b209ae973cc0c2606f8f1460c416` |
| Linguistic 4 | `8665a07bb1f9c99d204369a24c7d6d8fbe3debcc540d426f147de441885436a0` | `06cf73bd27e30f94fabf24a2fdd5f579776803ab84a6afbfb395d93ee6673a05` |

### A6000 batch-8 deployment timing

- Date: 2026-09-23
- Hardware: NVIDIA RTX A6000, 48 GB
- Config and data: the same complete WD fold-0 batch-8 timing condition
- Runtime: 100 seconds training and 2 seconds validation
- Startup caching: approximately 3 seconds validation and 10 seconds training
- Observed GPU memory: maximum 2,234 MiB
- Sampled utilization: 0–43% at one-second intervals
- Outcome: completed without an out-of-memory error

This run was slower in training than the RTX 4060 measurement despite much
more available memory. The observation suggests that batch 8 does not keep the
A6000 busy, although the utilization samples alone cannot distinguish data
loading, augmentation, padding, kernel-launch, or recurrent-model limitations.
No recognition conclusion may be drawn from the one-epoch metrics.

### A6000 batch-64 deployment timing and provisional choice

- Date: 2026-09-23
- Scope: complete WD fold 0; 2,047 train and 503 validation recordings
- Effective batches: 32 train and 8 validation
- Runtime: 16 seconds training and 1 second validation
- Observed GPU memory: maximum 7,248 MiB of 48 GB
- Sampled utilization: maximum 47% at one-second resolution
- Outcome: completed without an out-of-memory error

Batch 64 reduced A6000 training time by 84 seconds per epoch, a 5.9× speedup
over batch 8. It also matches TVA's established production batch size. The
tradeoff is fewer optimizer updates: 32 per epoch and 9,600 across 300 epochs
for WD fold 0, compared with 76,800 under batch 8. Each epoch still covers the
complete fold. The 300-epoch schedule, 30-epoch warmup, learning rate, and all
other settings remain unchanged. Batch 64 was provisionally frozen identically
across all 20 runs, but no production run used it before D022 selected the
complete laptop batch-32 protocol. Diagnostic CER/WER was not used for the
A6000 decision.

At 17 seconds per train-plus-validation epoch, one 300-epoch run is estimated
at 1 hour 25 minutes. Four fold-0 conditions are approximately 5 hours 40
minutes, and the complete 20-run five-fold matrix is approximately 28 hours 20
minutes when executed sequentially, excluding caching and backup overhead.

