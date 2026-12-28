# German Experiment Log (`ScaDS.AI / DHSD -> OnHW-Words500 RH`)

Back to [Master Experiment Overview](../EXPERIMENTS.md)

## Dataset and Method Summary

- **Evaluation dataset:** Right-handed OnHW-Words500 (`13`-channel IMU word recordings, `60`-class base alphabet including blank, WD & WI 5-fold splits)
- **Main track (`ScaDS.AI -> OnHW`):**
  - **`v2` (native German-finetuned DTLR, [D028](../DECISIONS.md#d028--upgrade-german-construction-to-scadsai-finetuned-dtlr-v2-evidence-k--145)):** `ScaDS.AI` (`4,858` clean prose lines / `370` pages; `min_count = 20`, `K = 145` allowed pairs with `exact_alignment_connected_rate >= 0.3709`) using ScaDS.AI-finetuned DTLR (`step 9,000`, `167` classes incl. `ß`) + `dominant-core-v3`.
  - **`v1` (zero-shot IAM DTLR reference, [D027](../DECISIONS.md#d027--automatic-german-construction-using-validated-scadsai-dtlr-evidence)):** identical `4,858` lines with zero-shot IAM DTLR (`checkpoint1799.pth`, `85` allowed pairs at `>= 0.40`).
- **Pilot & validation track (`DHSD -> OnHW`):** Zero-shot IAM DTLR and ScaDS.AI-finetuned DTLR validated against `2,781` manually labeled joins (`200` DHSD images); `75`-class manual-join Bigram pilot (`DHSD` Handwriting vs. `DHSD` Linguistic vs. in-domain `OnHW` fold-0 train-only Linguistic)
- **Metric rule:** CER and WER reported from the **same epoch**, selected by lowest validation CER (earliest epoch on a tie).

## Contents

- **Main Experiments (`ScaDS.AI -> OnHW`):** [ScaDS.AI v2 Drawn-Bigram 5-fold Control (30/30 verified, **90/90 `v2` folds**)](#2026-12-26--onhw-5-fold-cv-scadsai-v2-size--and-compression-matched-drawn-bigram-control-3030-verified) | [ScaDS.AI v2 Unigram 5-fold CV & 60-fold summary](#2026-12-22--onhw-5-fold-cv-scadsai-v2-117-class-unigram-wd--wi-complete-6060-v2-folds-verified) | [ScaDS.AI v2 BPE 5-fold CV (WD & WI)](#2026-12-21--onhw-5-fold-cv-scadsai-v2-205-class-bpe-wd--wi-complete-tinyx) | [ScaDS.AI v2 Bigram 5-fold CV (WD & WI)](#2026-12-21--onhw-5-fold-cv-scadsai-v2-205-class-bigram-wd--wi-complete-tinyx) | [OnHW 5-fold B0 character baseline](#2026-10-11--onhw-wdwi-character-baseline-combined-five-fold-results) | [ScaDS.AI v2 BPE & Unigram WI (12/12 complete)](#2026-12-17--onhw-fold-0-scadsai-v2-bpe--unigram-wi-results-1212-v2-suite-complete) | [ScaDS.AI v2 Bigram WI (205 cls)](#2026-12-16--onhw-fold-0-scadsai-v2-205-class-bigram-wi-results) | [ScaDS.AI v2 WD suite complete (Bigram / Unigram / BPE)](#2026-12-15--onhw-fold-0-scadsai-v2-wd-suite-complete-bigram-205--unigram-117--bpe-205) | [ScaDS.AI v2 BPE WD (205 cls)](#2026-12-14--onhw-fold-0-scadsai-v2-205-class-bpe-wd-results) | [ScaDS.AI v2 German DTLR & frozen tokenizers (K = 145)](#2026-12-13--scadsai-finetuned-german-dtlr-step-9000-unseen-dhsd-validation-and-frozen-scadsai-v2-tokenizer-suite-k--145) | [ScaDS.AI v1 validation & frozen tokenizers](#2026-12-06--zero-shot-iam-dtlr-validation-on-2781-dhsd-human-joins-and-frozen-scadsai-german-tokenizer-suite) | [ScaDS.AI v1 Bigram (145 cls)](#2026-12-07--onhw-fold-0-scadsai-145-class-bigram-results-wi-and-wd-complete) | [ScaDS.AI v1 BPE (145 cls)](#2026-12-08--onhw-fold-0-scadsai-145-class-bpe-results-wi-complete-wd-pending) | [ScaDS.AI v1 Unigram (96 cls) & 12-run summary](#2026-12-10--onhw-fold-0-scadsai-96-class-unigram-results-and-complete-12-run-summary)
- **Pilot & Controls (`DHSD -> OnHW`):** [DHSD DTLR diagnostic](#2026-11-21--dhsd-dtlr-checkpoint-diagnostic) | [DHSD manual-join prep](#2026-12-02--dhsd-manual-join-batches-13-evidence-and-matched-onhw-fold-0-bigram-pilot-prepared) | [DHSD 75-class pilot](#2026-12-03--onhw-fold-0-dhsd-manual-join-75-class-bigram-pilot-results) | [6-way comparison with in-domain OnHW controls](#2026-12-06--onhw-fold-0-in-domain-75-class-linguistic-bigram-controls-6-way-comparison)
- **Early B0 Fold-0 Records:** [B0 WD/WI fold 0 (2026-08-02)](#b0-character-baseline--wdrh-fold-0) | [OnHW WI 5-fold detail](#2026-10-11--onhw-wirh-character-baseline-all-five-folds-completed)

---
## 2026-12-26 — OnHW 5-fold CV: ScaDS.AI `v2` size- and compression-matched drawn-bigram control (30/30 verified)

Built, froze, ran, synced, and locally verified 5-fold (`0..4`) German
`ScaDS.AI v2 -> OnHW-Words500 RH` runs for three **size- and
compression-matched** drawn linguistic bigram controls
(`scadsai_bigram_v2_drawn/draw{0,1,2}`, WD & WI; **30 folds total**) on
NHR@FAU `tinyx` (`TinyGPU`, RTX 2080 Ti / RTX 3080, `torch 2.13.0+cu130`, CUDA
mixed precision; exact mirror of the English ED drawn-bigram control). This
brings the verified German `ScaDS.AI v2` 5-fold suite to **90/90** folds
(**190/190** total subword folds across German + English).

**Why this control was added:** The Step 1 compression audit
([audit_compression_both_languages.ipynb](../../notebooks/analysis/audit_compression_both_languages.ipynb))
found a large compression gap between `HW Bigram v2` (`1.3700` ScaDS.AI /
`1.3669` OnHW `c/tok`) and `Ling Bigram v2` (`1.6139` / `1.5572`, `−15.1%` /
`−12.2%`), larger than English ED's gap (`−7.1%`). These 3 draws isolate
connectivity from compression on German Bigram.

**Construction & frozen artifacts (`onhw_labels_read: false`):**
- Builder: [tva/scadsai_drawn_bigram_tokenizers.py](../../tva/scadsai_drawn_bigram_tokenizers.py);
  regression tests: [tests/test_scadsai_drawn_bigram_tokenizers.py](../../tests/test_scadsai_drawn_bigram_tokenizers.py)
  (`5/5 OK`, full suite `84` tests `OK` under `PYTHONHASHSEED=42`).
- Configs: `configs/thesis/onhw/scadsai_v2_drawn_bigram/bigram_linguistic_drawn{0,1,2}_{wd,wi}.yaml`
  (`blconv_b + bilstm_b + CTC`, 13 channels, `205` classes, `size_batch: 64`,
  `lr: 0.001`, `epoch: 300`, `epoch_warmup: 30`, `aug: true`, `num_concat: 0`,
  `cache: true`, `seed: 42`, `num_worker: 8`, `checkpoint: null`).
- Three frozen draws (`205` cls, `145` bigrams from the same `494`-pair
  `ScaDS.AI v2` pool with `n_exact_alignment >= 20`, identical across folds
  `0..4`, matching `HW Bigram v2` `78d592aa` `1.3700` ScaDS.AI word `c/tok`
  within `±0.001`):
  - `draw0`: `a8e3f283` (`seed=4`, `α=0.250`, `55/145` shared, ScaDS.AI `1.3703`, OnHW `1.3637`)
  - `draw1`: `56806b8a` (`seed=5`, `α=0.404`, `52/145` shared, ScaDS.AI `1.3705`, OnHW `1.3527`)
  - `draw2`: `5b01a327` (`seed=6`, `α=0.382`, `44/145` shared, ScaDS.AI `1.3704`, OnHW `1.3464`)

**Slurm arrays (30/30 `COMPLETED`, exit code `0:0`, `01:37:13`–`02:07:39`/fold):**
`1952561` (`draw0_wd`), `1952562` (`draw0_wi`), `1952563` (`draw1_wd`),
`1952564` (`draw1_wi`), `1952565` (`draw2_wd`), `1952566` (`draw2_wi`).

**Local verification:** All 30 synced folders under
`results/thesis/onhw/scadsai_v2/linguistic_bigram_v2_drawn{0,1,2}_{wd,wi}_cv_tinyx/`
passed (`ALL_OK=True`): `300/300` consecutive epochs (`0..299`), exact
protocol YAML, log, metrics JSON, predictions JSON, and non-empty
`checkpoints/{best_cer,best_wer,latest}.pth` (`0` intermediate numbered `.pth`
files).

**Metric rule:** CER and WER reported from the **same epoch**, selected by
lowest validation CER (earliest epoch on a tie). Aggregate means use equal
fold weights with population SD (`ddof=0`).

### 5-fold summary (`same-checkpoint @ best-CER`, 2 decimals)

Values are `mean ± SD (%)` across folds `0..4` (`ddof = 0`). Exact 4-decimal values are in the per-fold table below.

| Tokenizer | Variant | OnHW `c/tok` | WD CER | WD WER | WI CER | WI WER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Bigram** | Handwriting (`v2`) | 1.37 | 22.42 ± 4.82 | 52.57 ± 8.25 | 7.65 ± 6.34 | 14.04 ± 8.44 |
| | Drawn 0 (`1.3703` ScaDS) | 1.36 | 22.51 ± 4.69 | 53.25 ± 8.78 | 7.88 ± 6.62 | 14.16 ± 8.66 |
| | Drawn 1 (`1.3705` ScaDS) | 1.35 | 21.87 ± 4.89 | 52.82 ± 8.82 | 7.76 ± 6.55 | 14.25 ± 8.89 |
| | Drawn 2 (`1.3704` ScaDS) | 1.35 | 21.90 ± 4.84 | 52.37 ± 7.88 | 7.58 ± 6.39 | 13.93 ± 8.79 |
| | *3-draw per-fold avg* | *1.35* | *22.09 ± 4.78* | *52.81 ± 8.47* | *7.74 ± 6.52* | *14.11 ± 8.78* |
| | *Ref: `Ling Bigram v2`* | *1.56* | *24.68 ± 5.90* | *53.91 ± 8.96* | *7.72 ± 6.24* | *13.77 ± 8.31* |

#### Paired differences (`HW Bigram v2 − Control`, negative = HW better)

| Comparison | WD Δ CER | WD Δ WER | WI Δ CER | WI Δ WER |
| --- | ---: | ---: | ---: | ---: |
| HW vs. Drawn 0 | −0.09 (2/5) | −0.68 (4/5) | −0.23 (3/5) | −0.11 (2/5) |
| HW vs. Drawn 1 | +0.55 (2/5) | −0.25 (2/5) | −0.12 (2/5) | −0.20 (2/5) |
| HW vs. Drawn 2 | +0.52 (2/5) | +0.20 (2/5) | +0.06 (1/5) | +0.11 (1/5) |
| *HW vs. 3-draw avg* | ***+0.32 (2/5)*** | ***−0.24 (3/5)*** | ***−0.10 (3/5)*** | ***−0.07 (2/5)*** |
| *HW vs. `Ling Bigram v2`* | *−2.26 (5/5)* | *−1.34 (4/5)* | *−0.07 (4/5)* | *+0.28 (2/5)* |

- **Negative / confound-explained finding (important):**
  - On **OnHW WD**, matching vocabulary size and ScaDS.AI compression
    **eliminates** the `−2.2623 pp` CER advantage of `HW Bigram v2` (`Δ CER =
    +0.3247 pp`, `sd1 = 0.8331`, `2/5` folds vs. 3-draw avg; pooled `6/15` CER,
    `8/15` WER; `Δ WER = −0.2407 pp`, `sd1 = 1.0992`, `3/5` folds). Even within
    the matched block, WD CER still tracks actual OnHW compression (`draw0`
    `1.3637` → `22.51%`, `HW` `1.3669` → `22.42%`, `draw1` `1.3527` → `21.87%`,
    `draw2` `1.3464` → `21.90%`).
  - On **OnHW WI**, `HW Bigram v2` is near-tied with the 3-draw average
    (`Δ CER = −0.0959 pp`, `sd1 = 0.2650`, `3/5` folds; `Δ WER = −0.0678 pp`,
    `sd1 = 0.9140`, `2/5` folds; pooled `6/15` CER, `5/15` WER).
- **Cross-language contrast:** Under the exact same control design, English
  continuous sentences (`IAM -> ED`) retain a clear connectivity gain
  (`−2.0424 pp` WD / `−0.7768 pp` WI CER, `10/10` folds vs. 3-draw avg),
  whereas German isolated words (`ScaDS.AI v2 -> OnHW`) show no consistent
  connectivity advantage once compression is matched.

### Per-fold details (`same-checkpoint @ best-CER`)

| Variant | Fold | WD CER | WD WER | WI CER | WI WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Drawn 0** | 0 | 18.7577 | 39.8332 | 16.7781 | 26.1716 |
|  | 1 | 18.2579 | 51.1609 | 1.7751 | 5.6825 |
|  | 2 | 30.8679 | 66.7394 | 2.4218 | 7.1243 |
|  | 3 | 24.3163 | 57.1712 | 15.1021 | 23.1032 |
|  | 4 | 20.3385 | 51.3497 | 3.3030 | 8.7084 |
| | *Mean ± SD* | *22.51 ± 4.69* | *53.25 ± 8.78* | *7.88 ± 6.62* | *14.16 ± 8.66* |
| **Drawn 1** | 0 | 18.2389 | 40.0516 | 17.1244 | 27.5888 |
|  | 1 | 18.7521 | 51.7761 | 1.7285 | 5.7020 |
|  | 2 | 30.9614 | 67.4539 | 2.4402 | 7.0642 |
|  | 3 | 23.0847 | 54.6915 | 14.2332 | 22.1415 |
|  | 4 | 18.3187 | 50.1191 | 3.2886 | 8.7476 |
| | *Mean ± SD* | *21.87 ± 4.89* | *52.82 ± 8.82* | *7.76 ± 6.55* | *14.25 ± 8.89* |
| **Drawn 2** | 0 | 19.5814 | 41.6203 | 16.1132 | 26.2661 |
|  | 1 | 18.1234 | 49.9702 | 1.7393 | 5.3700 |
|  | 2 | 31.0042 | 65.5487 | 2.2525 | 6.5840 |
|  | 3 | 22.6310 | 55.1280 | 14.6242 | 22.8040 |
|  | 4 | 18.1604 | 49.5832 | 3.1952 | 8.6301 |
| | *Mean ± SD* | *21.90 ± 4.84* | *52.37 ± 7.88* | *7.58 ± 6.39* | *13.93 ± 8.79* |

<details>
<summary>Run provenance (GPU, epochs, indep. best WER, ep-299, SHA-256)</summary>

| Condition | Fold | GPU | Elapsed | Best ep | Indep. WER (ep) | ep-299 CER / WER | Metrics SHA | Config SHA |
| --- | ---: | --- | --- | ---: | --- | --- | --- | --- |
| Drawn 0 WD | 0 | RTX 2080 Ti | 01:41:19 | 265 | 39.7736 (254) | 18.8173 / 39.9921 | `b48eebf3` | `68fd7811` |
| Drawn 0 WD | 1 | RTX 2080 Ti | 01:42:47 | 265 | 50.8434 (284) | 18.4159 / 51.1609 | `44875f75` | `0b796245` |
| Drawn 0 WD | 2 | RTX 2080 Ti | 01:39:59 | 238 | 65.5884 (259) | 30.8912 / 65.7273 | `1682f717` | `19b9f378` |
| Drawn 0 WD | 3 | RTX 2080 Ti | 01:40:35 | 285 | 57.1117 (264) | 24.3690 / 57.3101 | `a7c10b29` | `b2f70ff2` |
| Drawn 0 WD | 4 | RTX 2080 Ti | 01:42:16 | 251 | 50.9131 (281) | 20.5989 / 51.4291 | `29dbd28c` | `37df8479` |
| Drawn 0 WI | 0 | RTX 2080 Ti | 01:44:34 | 232 | 26.1149 (267) | 17.2906 / 26.7196 | `a6e6b0a1` | `6a991dbe` |
| Drawn 0 WI | 1 | RTX 2080 Ti | 01:43:36 | 251 | 5.6825 (251) | 1.8289 / 5.7411 | `750a6720` | `c3d50b67` |
| Drawn 0 WI | 2 | RTX 2080 Ti | 01:46:52 | 261 | 7.0642 (268) | 2.4917 / 7.3244 | `411ef3db` | `0b4c2110` |
| Drawn 0 WI | 3 | RTX 2080 Ti | 01:43:55 | 261 | 22.8468 (257) | 15.1771 / 22.9109 | `035814a7` | `0e3cef93` |
| Drawn 0 WI | 4 | RTX 2080 Ti | 01:40:48 | 265 | 8.6497 (261) | 3.4791 / 8.9824 | `8673ba7d` | `6c9ba117` |
| Drawn 1 WD | 0 | RTX 2080 Ti | 01:41:26 | 272 | 39.9523 (247) | 18.2704 / 40.1906 | `167dd5b8` | `38628299` |
| Drawn 1 WD | 1 | RTX 3080 | 01:47:00 | 278 | 51.7761 (278) | 18.8059 / 51.9349 | `97ffb8c1` | `4792fbe0` |
| Drawn 1 WD | 2 | RTX 2080 Ti | 01:40:25 | 271 | 67.0371 (294) | 31.0510 / 67.0570 | `6669b015` | `e38d15d3` |
| Drawn 1 WD | 3 | RTX 2080 Ti | 01:39:54 | 279 | 54.6915 (260) | 23.2994 / 55.0288 | `885c3b91` | `5363d342` |
| Drawn 1 WD | 4 | RTX 2080 Ti | 01:40:29 | 283 | 50.1191 (283) | 18.3785 / 50.2382 | `0cb9acf7` | `5d0894eb` |
| Drawn 1 WI | 0 | RTX 2080 Ti | 01:37:13 | 269 | 27.2487 (280) | 17.2109 / 27.4187 | `4a9a0e92` | `a43936b4` |
| Drawn 1 WI | 1 | RTX 2080 Ti | 01:38:47 | 283 | 5.7020 (283) | 1.7608 / 5.8387 | `9c2d8fc6` | `a6e103e2` |
| Drawn 1 WI | 2 | RTX 2080 Ti | 01:41:31 | 263 | 6.9842 (249) | 2.5727 / 7.3044 | `de39f437` | `3b37ca54` |
| Drawn 1 WI | 3 | RTX 2080 Ti | 01:38:51 | 254 | 22.1415 (244) | 14.3596 / 22.3338 | `42eba4c6` | `372bd7b2` |
| Drawn 1 WI | 4 | RTX 2080 Ti | 01:40:08 | 253 | 8.7476 (253) | 3.4468 / 9.0020 | `5424a3c2` | `ba607a42` |
| Drawn 2 WD | 0 | RTX 3080 | 01:46:05 | 290 | 41.5806 (288) | 19.6305 / 41.7196 | `e323662c` | `c193675e` |
| Drawn 2 WD | 1 | RTX 3080 | 01:46:50 | 291 | 49.9702 (290) | 18.1638 / 50.1290 | `ed3007a2` | `9bd7d25e` |
| Drawn 2 WD | 2 | RTX 3080 | 01:48:23 | 274 | 64.9137 (238) | 31.2459 / 65.9258 | `13f6ad33` | `6b9d296f` |
| Drawn 2 WD | 3 | RTX 3080 | 01:49:45 | 286 | 54.8304 (241) | 22.7160 / 55.1875 | `88830d1b` | `dcc0e3ca` |
| Drawn 2 WD | 4 | RTX 3080 | 01:44:46 | 287 | 49.4641 (281) | 18.2484 / 49.7817 | `bc80e696` | `2cbdb51f` |
| Drawn 2 WI | 0 | RTX 3080 | 02:03:31 | 269 | 26.1149 (247) | 16.3729 / 26.4928 | `98d6ad3f` | `fe5b9841` |
| Drawn 2 WI | 1 | RTX 3080 | 02:07:39 | 284 | 5.3700 (284) | 1.7967 / 5.6044 | `3ff136cb` | `419a66a2` |
| Drawn 2 WI | 2 | RTX 3080 | 02:00:31 | 269 | 6.5840 (269) | 2.3629 / 6.9041 | `f28a450e` | `1bb8f2f7` |
| Drawn 2 WI | 3 | RTX 3080 | 01:51:47 | 261 | 22.6758 (266) | 14.8967 / 23.0819 | `44ffa910` | `910d8d21` |
| Drawn 2 WI | 4 | RTX 2080 Ti | 01:39:16 | 255 | 8.6106 (276) | 3.2527 / 8.7084 | `a4e67e69` | `cd2b0bef` |

</details>

---
## 2026-12-22 — OnHW 5-fold CV: ScaDS.AI `v2` 117-class Unigram WD & WI complete (60/60 `v2` folds verified)

Completed fresh 5-fold (`0..4`) OnHW-Words500 RH runs for `ScaDS.AI v2` 117-class
Unigram (Handwriting vs. Linguistic, WD & WI; 20 folds total) on NHR@FAU `tinyx`
(`TinyGPU`, RTX 2080 Ti / RTX 3080, `torch 2.13.0+cu130`, CUDA mixed precision,
code revision `409e0a2ae68cf4364b4c817c94d5ae1711438087` on branch
`handwriting-tokenizers-v1`). This completes and locally verifies all **60/60**
`ScaDS.AI v2` 5-fold CV folds (Bigram, BPE, and Unigram × HW/Ling × WD/WI).

All 20 Unigram folds were synced to WSL under
`results/thesis/onhw/scadsai_v2/{handwriting,linguistic}_unigram_v2_{wd,wi}_cv_tinyx/`
and verified locally: every fold contains `300` consecutive epochs (`0..299`),
saved config YAML, log, predictions JSON, and `best_cer.pth` / `best_wer.pth` /
`latest.pth`. Intermediate numbered `.pth` checkpoints were excluded from sync.

**Protocol (matched across all 60 folds):** `blconv_b + bilstm_b + CTC`, 13
channels, `size_batch: 64`, `lr: 0.001`, `epoch: 300`, `epoch_warmup: 30`,
`aug: true`, `num_concat: 0`, `cache: true`, `seed: 42`, `num_worker: 8`,
`PYTHONHASHSEED=42`, `MPLBACKEND=Agg`, fresh initialization (`checkpoint: null`).
Unigram Slurm arrays: WD `1935308` (HW) / `1935309` (Ling), WI `1935310` (HW) /
`1935311` (Ling) — all 20/20 `COMPLETED`, exit code `0:0`, `01:36:41`–`01:57:12`.

**Metric rule:** CER and WER reported from the **same epoch**, selected by
lowest validation CER (earliest epoch on a tie). Aggregate values are
equal-weight means over five folds with population SD (`ddof=0`).

### Complete 60-fold German `ScaDS.AI v2` scoreboard (vs. `B0` Character)

Values are `mean ± SD (%)` across folds `0..4` (`ddof = 0`), same-checkpoint at best-CER epoch, rounded to 2 decimals. **Bold** marks the better score within each matched `HW` vs. `Ling` pair (not vs. Character). Exact 4-decimal values are in the per-fold tables below.

| Tokenizer | Variant | #Classes | WD CER | WD WER | WI CER | WI WER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Character** | Baseline (`B0`, workstation) | 60 | 14.74 ± 3.34 | 44.39 ± 7.23 | 7.31 ± 6.12 | 15.38 ± 9.11 |
| **Bigram** | Handwriting (`v2`) | 205 | **22.42 ± 4.82** | **52.57 ± 8.25** | **7.65 ± 6.34** | 14.04 ± 8.44 |
| | Linguistic (`v2`) | 205 | 24.68 ± 5.90 | 53.91 ± 8.96 | 7.72 ± 6.24 | **13.77 ± 8.31** |
| **BPE** | Handwriting (`v2`) | 205 | 22.45 ± 5.39 | 52.83 ± 8.51 | **7.86 ± 6.49** | **14.84 ± 8.89** |
| | Linguistic (`v2`) | 205 | **20.27 ± 4.72** | **51.26 ± 7.89** | 8.01 ± 6.56 | 15.00 ± 8.82 |
| **Unigram** | Handwriting (`v2`) | 117 | 18.18 ± 4.13 | 49.22 ± 7.48 | **7.58 ± 6.36** | **14.75 ± 8.76** |
| | Linguistic (`v2`) | 117 | **18.01 ± 3.96** | **48.10 ± 6.52** | 7.83 ± 6.72 | 14.89 ± 9.35 |

#### Paired differences (`HW − Ling`, negative = HW better)

| Tokenizer | WD Δ CER | WD Δ WER | WI Δ CER | WI Δ WER |
| --- | ---: | ---: | ---: | ---: |
| **Bigram** | **−2.26 (5/5)** | **−1.34 (4/5)** | **−0.07 (4/5)** | +0.28 (2/5) |
| **BPE** | +2.17 (0/5) | +1.57 (1/5) | **−0.15 (3/5)** | **−0.16 (3/5)** |
| **Unigram** | +0.17 (3/5) | +1.12 (1/5) | **−0.25 (2W/1T/2L)** | **−0.14 (2/5)** |

- **WI (unseen writers):** Handwriting beats Linguistic on mean CER in all **3/3
  subword families** (`−0.0718`, `−0.1535`, `−0.2515` pp). **HW Unigram** sets
  the lowest subword WI CER (`7.5809%`), while **all 6/6 subword tokenizers**
  reduce WI WER below `B0` Character (`15.3823%`).
- **WD (seen writers):** Output vocabulary size strongly tracks error (`60` cls
  `14.74%` < `117` cls `18.01–18.18%` < `205` cls `20.27–24.68%`). Between
  matched pairs, Handwriting leads sharply on **Bigram** (`−2.2623` pp CER, 5/5
  folds; `−1.3412` pp WER, 4/5 folds), while Linguistic leads on **BPE**
  (`−2.1740` pp CER, 5/5 folds) and **Unigram** (`−0.1666` pp CER, `−1.1231` pp WER).

### Unigram per-fold details (`same-checkpoint @ best-CER`)

| Variant | Fold | WD CER | WD WER | WI CER | WI WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| **HW Unigram** | 0 | 15.9743 | 39.8729 | 16.0127 | 26.6062 |
|  | 1 | 14.8625 | 47.0927 | 1.7751 | 6.1707 |
|  | 2 | 26.0980 | 62.5719 | 2.1421 | 7.0642 |
|  | 3 | 18.3203 | 50.2281 | 14.6321 | 24.0436 |
|  | 4 | 15.6234 | 46.3478 | 3.3426 | 9.8630 |
| | *Mean ± SD* | *18.18 ± 4.13* | *49.22 ± 7.48* | *7.58 ± 6.36* | *14.75 ± 8.76* |
| **Ling Unigram** | 0 | 16.2758 | 41.5409 | 16.5980 | 27.7022 |
|  | 1 | 14.9197 | 46.9538 | 1.7106 | 6.1316 |
|  | 2 | 25.2718 | 59.8531 | 2.1421 | 6.8841 |
|  | 3 | 19.0212 | 49.3950 | 15.4694 | 24.7489 |
|  | 4 | 14.5572 | 42.7551 | 3.2419 | 9.0020 |
| | *Mean ± SD* | *18.01 ± 3.96* | *48.10 ± 6.52* | *7.83 ± 6.72* | *14.89 ± 9.35* |

<details>
<summary>Run provenance (GPU, epochs, indep. best WER, ep-299, SHA-256)</summary>

| Condition | Fold | GPU | Best ep | Indep. WER (ep) | ep-299 CER / WER | Metrics SHA | Config SHA |
| --- | ---: | --- | ---: | --- | --- | --- | --- |
| HW Unigram WD | 0 | RTX 2080 Ti | 285 | 39.8729 (285) | 16.0655 / 40.0318 | `dd8f7567` | `3c751b95` |
| HW Unigram WD | 1 | RTX 2080 Ti | 284 | 47.0530 (285) | 14.9566 / 47.1919 | `c1508bdd` | `b5f33459` |
| HW Unigram WD | 2 | RTX 2080 Ti | 256 | 62.5719 (256) | 26.7449 / 62.6910 | `8c95ec6e` | `b36f8759` |
| HW Unigram WD | 3 | RTX 3080 | 275 | 50.0496 (267) | 18.4216 / 50.3075 | `e4fe4898` | `aae8d23e` |
| HW Unigram WD | 4 | RTX 3080 | 284 | 46.0699 (273) | 15.7113 / 46.3875 | `b199d174` | `936a6a70` |
| Ling Unigram WD | 0 | RTX 2080 Ti | 273 | 41.4416 (265) | 16.3459 / 41.6998 | `79746495` | `c52b6b13` |
| Ling Unigram WD | 1 | RTX 2080 Ti | 291 | 46.8942 (260) | 14.9802 / 47.0530 | `e3afe7b4` | `ac1abd55` |
| Ling Unigram WD | 2 | RTX 3080 | 285 | 59.8531 (285) | 25.2991 / 60.0913 | `62f38998` | `f35f77e7` |
| Ling Unigram WD | 3 | RTX 3080 | 266 | 49.2561 (265) | 19.1792 / 49.9504 | `30dffeac` | `f81125c6` |
| Ling Unigram WD | 4 | RTX 3080 | 289 | 42.4573 (278) | 14.5642 / 42.5764 | `53174704` | `ca9566f5` |
| HW Unigram WI | 0 | RTX 2080 Ti | 265 | 26.6062 (265) | 16.5460 / 27.4187 | `da2afa5d` | `abcdb6e7` |
| HW Unigram WI | 1 | RTX 2080 Ti | 255 | 6.0340 (278) | 1.8756 / 6.2878 | `2230d716` | `5e68543e` |
| HW Unigram WI | 2 | RTX 3080 | 234 | 6.9442 (232) | 2.2672 / 7.1043 | `e89040f0` | `b399d89f` |
| HW Unigram WI | 3 | RTX 2080 Ti | 250 | 23.7871 (249) | 14.9560 / 24.4069 | `babd8eaa` | `0e504cf4` |
| HW Unigram WI | 4 | RTX 2080 Ti | 244 | 9.8630 (244) | 3.5654 / 10.3718 | `2d07406a` | `d23f893f` |
| Ling Unigram WI | 0 | RTX 3080 | 268 | 27.6455 (265) | 16.9027 / 28.1746 | `6c093f27` | `6aa5d0f4` |
| Ling Unigram WI | 1 | RTX 3080 | 286 | 6.1316 (277) | 1.7500 / 6.2683 | `cde133d1` | `db67dee7` |
| Ling Unigram WI | 2 | RTX 2080 Ti | 276 | 6.8441 (264) | 2.2378 / 7.0442 | `0972c24a` | `4d3129b3` |
| Ling Unigram WI | 3 | RTX 2080 Ti | 245 | 24.3001 (277) | 15.6313 / 24.4283 | `b40e8b96` | `232d4409` |
| Ling Unigram WI | 4 | RTX 3080 | 279 | 9.0020 (279) | 3.3605 / 9.4129 | `a120089a` | `8ca5b022` |

</details>

---
## 2026-12-21 — OnHW 5-fold CV: ScaDS.AI `v2` 205-class BPE WD & WI complete (`tinyx`)

Completed fresh 5-fold (`0..4`) OnHW-Words500 RH runs for `ScaDS.AI v2` 205-class
BPE (Handwriting vs. Linguistic, WD & WI; 20 folds total) on NHR@FAU `tinyx`
(`TinyGPU`, RTX 2080 Ti / RTX 3080, `torch 2.13.0+cu130`, CUDA mixed precision,
code revision `409e0a2ae68cf4364b4c817c94d5ae1711438087` on branch
`handwriting-tokenizers-v1`).

All 20 folds were synced to WSL under
`results/thesis/onhw/scadsai_v2/{handwriting,linguistic}_bpe_v2_{wd,wi}_cv_tinyx/`
and verified locally: every fold contains `300` consecutive epochs (`0..299`),
saved config YAML, log, predictions JSON, and `best_cer.pth` / `best_wer.pth` /
`latest.pth`. Intermediate numbered `.pth` checkpoints were excluded from sync.

**Protocol (matched across all 20 folds):** `blconv_b + bilstm_b + CTC`, 13
channels, `size_batch: 64`, `lr: 0.001`, `epoch: 300`, `epoch_warmup: 30`,
`aug: true`, `num_concat: 0`, `cache: true`, `seed: 42`, `num_worker: 8`,
`PYTHONHASHSEED=42`, `MPLBACKEND=Agg`, fresh initialization (`checkpoint: null`).
Slurm arrays: WD `1930666` (HW) / `1930667` (Ling), WI `1930668` (HW) /
`1930669` (Ling) — all 20/20 `COMPLETED`, exit code `0:0`, `01:36:27`–`01:56:23`.

**Metric rule:** CER and WER reported from the **same epoch**, selected by
lowest validation CER (earliest epoch on a tie). Aggregate values are
equal-weight means over five folds with population SD (`ddof=0`).

### 5-fold aggregate vs. `B0` Character baseline (same-checkpoint @ best-CER)

| Tokenizer | Variant | #Classes | WD CER | WD WER | WI CER | WI WER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Character** | Baseline (`B0`, workstation) | 60 | 14.74 ± 3.34 | 44.39 ± 7.23 | 7.31 ± 6.12 | 15.38 ± 9.11 |
| **BPE** | Handwriting (`v2`, `tinyx`) | 205 | 22.45 ± 5.39 | 52.83 ± 8.51 | **7.86 ± 6.49** | **14.84 ± 8.89** |
| | Linguistic (`v2`, `tinyx`) | 205 | **20.27 ± 4.72** | **51.26 ± 7.89** | 8.01 ± 6.56 | 15.00 ± 8.82 |

- **WD (HW vs. Ling):** Linguistic BPE beats Handwriting BPE on **CER in 5/5
  folds** (`−2.1740` pp mean) and on WER (`−1.5721` pp same-checkpoint; 3 wins,
  1 loss, 1 tie on fold 3; `−1.8300` pp indep. best WER).
- **WI (HW vs. Ling):** Handwriting BPE beats Linguistic BPE on **both CER
  (`−0.1535` pp, 3/5 folds) and WER (`−0.1627` pp same-checkpoint; `−0.1967` pp
  indep. best WER, 3/5 folds)**, reversing the fold-0 ordering where Linguistic
  led both metrics. Both cut WI WER below `B0` Character (`15.3823%`).

### Per-fold details (`same-checkpoint @ best-CER`)

| Variant | Fold | WD CER | WD WER | WI CER | WI WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| **HW BPE** | 0 | 19.2765 | 41.4019 | 17.0135 | 27.5510 |
|  | 1 | 17.8478 | 48.3826 | 2.1302 | 6.6589 |
|  | 2 | 32.9255 | 67.2356 | 2.2525 | 7.0642 |
|  | 3 | 21.7235 | 52.3507 | 14.4189 | 23.5734 |
|  | 4 | 20.4546 | 54.8035 | 3.4648 | 9.3346 |
| | *Mean ± SD* | *22.45 ± 5.39* | *52.83 ± 8.51* | *7.86 ± 6.49* | *14.84 ± 8.89* |
| **Ling BPE** | 0 | 17.1066 | 40.9253 | 16.6118 | 27.4187 |
|  | 1 | 16.7586 | 49.8710 | 1.9258 | 6.4245 |
|  | 2 | 29.1610 | 65.0923 | 2.4328 | 7.3244 |
|  | 3 | 21.1076 | 52.3507 | 15.3785 | 23.8085 |
|  | 4 | 17.2244 | 48.0746 | 3.6984 | 10.0196 |
| | *Mean ± SD* | *20.27 ± 4.72* | *51.26 ± 7.89* | *8.01 ± 6.56* | *15.00 ± 8.82* |

<details>
<summary>Run provenance (GPU, epochs, indep. best WER, ep-299, SHA-256)</summary>

| Condition | Fold | GPU | Best ep | Indep. WER (ep) | ep-299 CER / WER | Metrics SHA | Config SHA |
| --- | ---: | --- | ---: | --- | --- | --- | --- |
| HW BPE WD | 0 | RTX 2080 Ti | 262 | 41.4019 (262) | 19.3851 / 41.6600 | `9e137229` | `fcb4e8b6` |
| HW BPE WD | 1 | RTX 2080 Ti | 256 | 48.1842 (248) | 17.8646 / 48.7200 | `ca83e797` | `58f49877` |
| HW BPE WD | 2 | RTX 2080 Ti | 244 | 66.9776 (259) | 33.2177 / 67.2554 | `70d118ed` | `ea9996db` |
| HW BPE WD | 3 | RTX 3080 | 245 | 51.8945 (283) | 22.0921 / 52.1325 | `5c4f22d4` | `ba65a298` |
| HW BPE WD | 4 | RTX 2080 Ti | 279 | 54.7439 (285) | 20.6130 / 54.8233 | `d8ca2fc9` | `46717220` |
| Ling BPE WD | 0 | RTX 3080 | 274 | 40.7069 (281) | 17.2398 / 41.0445 | `df0aa3a5` | `19098e9d` |
| Ling BPE WD | 1 | RTX 3080 | 277 | 49.8115 (276) | 17.0073 / 50.2679 | `3041e50c` | `489ff699` |
| Ling BPE WD | 2 | RTX 3080 | 263 | 64.1992 (243) | 29.4572 / 65.3304 | `b1ff2883` | `a75db2e1` |
| Ling BPE WD | 3 | RTX 3080 | 274 | 51.5374 (214) | 21.1968 / 52.5094 | `f717a72f` | `bce262af` |
| Ling BPE WD | 4 | RTX 3080 | 279 | 47.7967 (298) | 17.3616 / 47.8166 | `26b603f2` | `8f75d873` |
| HW BPE WI | 0 | RTX 3080 | 219 | 27.3054 (228) | 17.2663 / 27.6455 | `7e8d991f` | `de3e3921` |
| HW BPE WI | 1 | RTX 3080 | 279 | 6.5612 (274) | 2.1660 / 6.7174 | `662dd2d2` | `56984965` |
| HW BPE WI | 2 | RTX 3080 | 249 | 7.0642 (249) | 2.4439 / 7.6046 | `3ad1dc7c` | `1f5964b6` |
| HW BPE WI | 3 | RTX 3080 | 245 | 23.4024 (257) | 14.9362 / 23.5093 | `e82b179a` | `b74ce022` |
| HW BPE WI | 4 | RTX 2080 Ti | 251 | 9.3346 (251) | 3.5582 / 9.5890 | `2a6a7dd2` | `1b597aba` |
| Ling BPE WI | 0 | RTX 2080 Ti | 266 | 27.3998 (264) | 17.0516 / 27.5699 | `e8c1b697` | `9cd797a2` |
| Ling BPE WI | 1 | RTX 2080 Ti | 267 | 6.2488 (273) | 1.9939 / 6.4441 | `071a1b17` | `7d242a46` |
| Ling BPE WI | 2 | RTX 2080 Ti | 266 | 7.3244 (266) | 2.4844 / 7.5645 | `8df04aa6` | `e7864cf6` |
| Ling BPE WI | 3 | RTX 3080 | 249 | 23.6589 (242) | 15.6550 / 23.9581 | `e1196913` | `839914c1` |
| Ling BPE WI | 4 | RTX 3080 | 264 | 10.0196 (264) | 3.8529 / 10.4305 | `09a65adc` | `5523d219` |

</details>

---
## 2026-12-21 — OnHW 5-fold CV: ScaDS.AI `v2` 205-class Bigram WD & WI complete (`tinyx`)

Completed fresh 5-fold (`0..4`) OnHW-Words500 RH runs for `ScaDS.AI v2` 205-class
Bigram (Handwriting vs. Linguistic, WD & WI; 20 folds total) on NHR@FAU `tinyx`
(`TinyGPU`, RTX 2080 Ti / RTX 3080, `torch 2.13.0+cu130`, CUDA mixed precision,
code revision `409e0a2ae68cf4364b4c817c94d5ae1711438087` on branch
`handwriting-tokenizers-v1`).

All 20 folds were synced to WSL under
`results/thesis/onhw/scadsai_v2/{handwriting,linguistic}_bigram_v2_{wd,wi}_cv_tinyx/`
and verified locally: every fold contains `300` consecutive epochs (`0..299`),
saved config YAML, log, predictions JSON, and `best_cer.pth` / `best_wer.pth` /
`latest.pth`. Intermediate numbered `.pth` checkpoints were excluded from sync.

**Protocol (matched across all 20 folds):** `blconv_b + bilstm_b + CTC`, 13
channels, `size_batch: 64`, `lr: 0.001`, `epoch: 300`, `epoch_warmup: 30`,
`aug: true`, `num_concat: 0`, `cache: true`, `seed: 42`, `num_worker: 8` (set
to match 8 allocated CPU cores on TinyGPU; differs from `16` in the earlier
fold-0 configs), `tokenizer: bigram` (greedy), `PYTHONHASHSEED=42`,
`MPLBACKEND=Agg`, fresh initialization (`checkpoint: null`). Slurm arrays:
WD `1928237` (HW) / `1928238` (Ling), all `COMPLETED` (`0:0`, `01:39:33`–`01:52:45`);
WI `1929744` (HW) / `1929745` (Ling), all 20/20 `COMPLETED` (`0:0`, `01:39:09`–`02:05:28`,
verified via `sacct -M tinygpu`).

**Metric rule:** CER and WER reported from the **same epoch**, selected by
lowest validation CER (earliest epoch on a tie). Aggregate values are
equal-weight means over five folds with population SD (`ddof=0`).

### 5-fold aggregate vs. `B0` Character baseline (same-checkpoint @ best-CER)

| Tokenizer | Variant | #Classes | WD CER | WD WER | WI CER | WI WER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Character** | Baseline (`B0`, workstation) | 60 | 14.74 ± 3.34 | 44.39 ± 7.23 | 7.31 ± 6.12 | 15.38 ± 9.11 |
| **Bigram** | Handwriting (`v2`, `tinyx`) | 205 | **22.42 ± 4.82** | **52.57 ± 8.25** | **7.65 ± 6.34** | 14.04 ± 8.44 |
| | Linguistic (`v2`, `tinyx`) | 205 | 24.68 ± 5.90 | 53.91 ± 8.96 | 7.72 ± 6.24 | **13.77 ± 8.31** |

- **WD (HW vs. Ling):** Handwriting beats Linguistic on **CER in 5/5 folds**
  (`−2.2623` pp mean) and on **WER in 4/5 folds** (`−1.3412` pp same-checkpoint;
  `−1.4206` pp indep. best WER). Both 205-class Bigrams trail `B0` Character on
  WD (`+7.68` to `+9.94` pp CER).
- **WI (HW vs. Ling):** Handwriting beats Linguistic on **CER in 4/5 folds**
  (`−0.0718` pp mean), while Linguistic leads **WER in 3/5 folds** (`−0.2775` pp
  same-checkpoint; `−0.1427` pp indep. best WER). Both cut WI WER vs. `B0`
  Character by `1.34–1.62` pp, while Character retains the lowest WI CER.
- **Provenance note:** Fresh `tinyx` fold-0 values differ slightly from earlier
  local RTX 4060 fold-0 values (e.g., HW Bigram WD `19.17%` vs. `18.06%` CER)
  because of different GPU/PyTorch/CUDA stacks. All five folds of each `tinyx`
  run share the same software stack and batch size; per-fold GPU models are
  recorded in the Slurm `.out` logs (mix of RTX 2080 Ti and RTX 3080).

### Per-fold details (`same-checkpoint @ best-CER`)

| Variant | Fold | WD CER | WD WER | WI CER | WI WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| **HW Bigram** | 0 | 19.1713 | 41.1438 | 16.1166 | 25.1134 |
|  | 1 | 17.8679 | 48.9978 | 1.8110 | 6.0145 |
|  | 2 | 31.4134 | 66.2433 | 2.3151 | 6.7040 |
|  | 3 | 23.0685 | 55.3462 | 14.6203 | 23.4879 |
|  | 4 | 20.5672 | 51.1314 | 3.3641 | 8.9041 |
| | *Mean ± SD* | *22.42 ± 4.82* | *52.57 ± 8.25* | *7.65 ± 6.34* | *14.04 ± 8.44* |
| **Ling Bigram** | 0 | 20.7382 | 41.4615 | 16.4144 | 25.1890 |
|  | 1 | 18.7689 | 48.0849 | 1.9186 | 5.6825 |
|  | 2 | 35.1701 | 66.6601 | 2.3666 | 6.5439 |
|  | 3 | 26.9659 | 60.8411 | 14.1306 | 22.4193 |
|  | 4 | 21.7566 | 52.5208 | 3.7559 | 9.0020 |
| | *Mean ± SD* | *24.68 ± 5.90* | *53.91 ± 8.96* | *7.72 ± 6.24* | *13.77 ± 8.31* |

<details>
<summary>Run provenance (GPU, epochs, indep. best WER, ep-299, SHA-256)</summary>

| Condition | Fold | GPU | Best ep | Indep. WER (ep) | ep-299 CER / WER | Metrics SHA | Config SHA |
| --- | ---: | --- | ---: | --- | --- | --- | --- |
| HW Bigram WD | 0 | RTX 2080 Ti | 294 | 41.0048 (262) | 19.1783 / 41.1636 | `e437ae87` | `36b9c384` |
| HW Bigram WD | 1 | RTX 3080 | 287 | 48.2635 (267) | 17.9117 / 49.0970 | `3e3ac2e5` | `b4f7ee11` |
| HW Bigram WD | 2 | RTX 3080 | 294 | 65.9853 (281) | 31.4407 / 66.2830 | `7bec2e05` | `7482aa7f` |
| HW Bigram WD | 3 | RTX 3080 | 242 | 55.3462 (242) | 23.3197 / 55.6437 | `9918c009` | `cc6a8bf9` |
| HW Bigram WD | 4 | RTX 3080 | 273 | 51.1314 (273) | 20.6833 / 51.6475 | `8d646770` | `43f43e94` |
| Ling Bigram WD | 0 | RTX 3080 | 290 | 41.3820 (241) | 20.7768 / 41.4218 | `b62d2615` | `bc020227` |
| Ling Bigram WD | 1 | RTX 3080 | 260 | 47.7079 (282) | 18.8429 / 47.8468 | `20625014` | `a5402c4d` |
| Ling Bigram WD | 2 | RTX 3080 | 275 | 66.6402 (278) | 35.3766 / 66.8585 | `e6ff1cea` | `ded44a0f` |
| Ling Bigram WD | 3 | RTX 2080 Ti | 267 | 60.5832 (213) | 27.2698 / 61.1188 | `93642045` | `d18998f6` |
| Ling Bigram WD | 4 | RTX 3080 | 283 | 52.5208 (283) | 21.8445 / 52.6002 | `d1ef74e8` | `63715a73` |
| HW Bigram WI | 0 | RTX 3080 | 258 | 25.1134 (258) | 16.4941 / 25.3212 | `e5843bd5` | `f3470f63` |
| HW Bigram WI | 1 | RTX 3080 | 250 | 5.8192 (265) | 1.9078 / 6.0535 | `3d05200a` | `69427212` |
| HW Bigram WI | 2 | RTX 3080 | 282 | 6.6840 (284) | 2.3703 / 6.8441 | `c1a8705f` | `09c048a2` |
| HW Bigram WI | 3 | RTX 2080 Ti | 211 | 22.5476 (257) | 14.8809 / 22.6544 | `366bd770` | `c7e1cad6` |
| HW Bigram WI | 4 | RTX 2080 Ti | 270 | 8.8650 (285) | 3.4396 / 9.0411 | `557cf0f5` | `18adcb7b` |
| Ling Bigram WI | 0 | RTX 3080 | 283 | 24.9244 (264) | 16.6153 / 25.5291 | `b991f85b` | `78ba3216` |
| Ling Bigram WI | 1 | RTX 3080 | 281 | 5.6825 (281) | 1.9903 / 5.8387 | `05fc3811` | `470fb8f6` |
| Ling Bigram WI | 2 | RTX 2080 Ti | 228 | 6.5439 (228) | 2.5248 / 6.7040 | `3b25cc70` | `d6546bcf` |
| Ling Bigram WI | 3 | RTX 2080 Ti | 210 | 22.1629 (288) | 14.4899 / 22.3552 | `f884238b` | `1c2e4761` |
| Ling Bigram WI | 4 | RTX 3080 | 266 | 9.0020 (266) | 3.9572 / 9.1781 | `04b12685` | `18f89c1e` |

</details>

---
## 2026-12-17 — OnHW fold-0 ScaDS.AI `v2` BPE & Unigram WI results (`12/12` `v2` suite complete)

Completed the final four B0-matched OnHW-Words500 WI/RH fold-0 ScaDS.AI `v2`
runs (`bpe_handwriting_wi.yaml`, `bpe_linguistic_wi.yaml`,
`unigram_handwriting_wi.yaml`, `unigram_linguistic_wi.yaml`; `BLConv-B +
BiLSTM-B + CTC`, raw 13-channel IMU, seed 42, batch size 64, 300 epochs,
`PYTHONHASHSEED=42`, `MPLBACKEND=Agg`), completing the entire **`12/12` `ScaDS.AI
v2` fold-0 suite**. Every run completed all `300` epochs (`0..299`, zero missing
epochs).

**Metric rule:** CER and WER are reported from the **same epoch**, selected by
lowest validation CER (earliest epoch on a tie). Independently selected best
WER is listed separately.

| Split | Condition | Classes | Train c/tok (used) | CER (%) | WER at best-CER ep (%) | Best-CER ep | Indep. best WER (%) (ep) | Final ep-299 CER / WER (%) |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| WI/RH f0 | B0 Character ref (`cv_workstation/0`) | 60 | 1.0000 | 15.6041 | 28.2880 | 244 | 27.9478 (269) | — |
| WI/RH f0 | ScaDS.AI `v2` Linguistic BPE (`K=145`) | 205 | 1.4421 (93/145) | **[16.0612](../../results/thesis/onhw/scadsai_v2/linguistic_bpe_v2_wi/0/train_20261217014122.json)** | 26.2472 | 287 | 26.2283 (286) | 16.1790 / 26.4172 |
| WI/RH f0 | ScaDS.AI `v2` Handwriting BPE (`K=145`) | 205 | 1.4030 (97/145) | [16.6499](../../results/thesis/onhw/scadsai_v2/handwriting_bpe_v2_wi/0/train_20261216234847.json) | **26.1716** | 285 | **26.1716 (285)** | 16.7642 / 26.3605 |
| WI/RH f0 | ScaDS.AI `v2` Linguistic Unigram (`K=145`) | 117 | 1.2716 (43/57) | [16.5911](../../results/thesis/onhw/scadsai_v2/linguistic_unigram_v2_wi/0/train_20261217052702.json) | 27.5510 | 221 | 27.5321 (294) | 16.7711 / 27.5510 |
| WI/RH f0 | **ScaDS.AI `v2` Handwriting Unigram (`K=145`)** | 117 | 1.2271 (42/57) | **[15.8050](../../results/thesis/onhw/scadsai_v2/handwriting_unigram_v2_wi/0/train_20261217033406.json)** | **26.1905** | 256 | **26.1905 (256)** | 16.5218 / 27.0597 |

### Observations (`v2` WI completion & `12/12` `v2` overview)

- **Unigram WI (`117` classes):** `ScaDS.AI v2` Handwriting Unigram (`15.8050%`
  CER / `26.1905%` WER) beats Linguistic Unigram (`16.5911% / 27.5510%`)
  decisively on both metrics (**−0.7861 CER / −1.3605 WER**) and achieves the
  **lowest subword CER on OnHW WI fold 0 across the entire thesis** (within
  `+0.2009` of `B0 Character`).
- **BPE WI (`205` classes):** Linguistic BPE leads CER (`16.0612%` vs.
  `16.6499%`, `−0.5887`), while Handwriting BPE slightly leads WER (`26.1716%`
  vs. `26.2472%`, `−0.0756`) — the exact same CER-vs-WER trade-off seen in
  `v2` BPE WD.
- **Complete `12/12` `v2` fold-0 pattern:** Handwriting beats Linguistic on
  **`3/6` CER** (Bigram WD `−2.50`, Bigram WI `−0.38`, Unigram WI `−0.79`) and
  **`4/6` WER** (Bigram WD `−1.75`, BPE WD `−0.56`, BPE WI `−0.08`, Unigram WI
  `−1.36`). All `6` WI subword runs beat `B0 Character` (`28.2880%`) on WER by
  `0.74–3.08` points.

### Reproducibility identifiers (`v2` BPE & Unigram WI runs)

**ScaDS.AI `v2` Handwriting BPE WI (`handwriting_bpe_v2_wi`, 300/300 epochs):**

- Metrics [train_20261216234847.json](../../results/thesis/onhw/scadsai_v2/handwriting_bpe_v2_wi/0/train_20261216234847.json):
  SHA-256 `451be43ccc8bb7461557ca8567b08a031a575489908cfc10416b2e283469d1fc`.
- Config [train_20261216234847.yaml](../../results/thesis/onhw/scadsai_v2/handwriting_bpe_v2_wi/0/train_20261216234847.yaml):
  SHA-256 `d70fbcef410463294ff7d47b321290081ee2a2c4b1456b304dc6b62921a9496f`.
- Log [train_20261216234847.log](../../results/thesis/onhw/scadsai_v2/handwriting_bpe_v2_wi/0/train_20261216234847.log):
  SHA-256 `bc1a5c974be860ac4cda0c569cec2c0ef9ff93277df3ce5303f9351274c1646e`.
- Predictions `train_preds_20261216234847.json`:
  SHA-256 `1795e9c433c71b6f87972976f3eeff4782b0e11ac2bd5c24a783e16f8ff083a1`.
- `checkpoints/best_cer.pth` & `best_wer.pth` (ep 285):
  `6655baeca12273960bdde214779de167f0d4351ddae3ca9754e2c26854c00d0c`.

**ScaDS.AI `v2` Linguistic BPE WI (`linguistic_bpe_v2_wi`, 300/300 epochs):**

- Metrics [train_20261217014122.json](../../results/thesis/onhw/scadsai_v2/linguistic_bpe_v2_wi/0/train_20261217014122.json):
  SHA-256 `d3dd1efc323e6f2b250394bb89e7acf38575822aea506f3f0b1be343fdebe4c9`.
- Config [train_20261217014122.yaml](../../results/thesis/onhw/scadsai_v2/linguistic_bpe_v2_wi/0/train_20261217014122.yaml):
  SHA-256 `95259feaf75f25a7d7a388f78f9c6c6b9d99422a09edf9fb05216772bd7466fe`.
- Log [train_20261217014122.log](../../results/thesis/onhw/scadsai_v2/linguistic_bpe_v2_wi/0/train_20261217014122.log):
  SHA-256 `53fb4631df91d3b8e877c9f659d46e275f05d81a63665827f307d4d120a85305`.
- Predictions `train_preds_20261217014122.json`:
  SHA-256 `5bdc80811753f7e18bbbce5574d4bdb2329e7fbc6a621f9556a2eed924e47503`.
- `checkpoints/best_cer.pth` (ep 287): `41d4fc4db309e2352c33f6ab10cb3ab54e469db59446389f28330a9c3c0dec68`.
- `checkpoints/best_wer.pth` (ep 286): `004b88adb23d9ac70a3ebc428a579394ceb9b7a1fc6eaf566dae051c4bbdfbba`.

**ScaDS.AI `v2` Handwriting Unigram WI (`handwriting_unigram_v2_wi`, 300/300 epochs):**

- Metrics [train_20261217033406.json](../../results/thesis/onhw/scadsai_v2/handwriting_unigram_v2_wi/0/train_20261217033406.json):
  SHA-256 `093ea0936b61c6495b3d1af61015b3934792db256a6d8bf5cdc9de003712aa12`.
- Config [train_20261217033406.yaml](../../results/thesis/onhw/scadsai_v2/handwriting_unigram_v2_wi/0/train_20261217033406.yaml):
  SHA-256 `43b215b020788e3c3cfccad0b70429cb573380b041383344aa48552289d2a6f9`.
- Log [train_20261217033406.log](../../results/thesis/onhw/scadsai_v2/handwriting_unigram_v2_wi/0/train_20261217033406.log):
  SHA-256 `11b761bb57bb745dd7367045cbab7dbd5f80c498e207047d42dbd7f6071030a7`.
- Predictions `train_preds_20261217033406.json`:
  SHA-256 `8ee987067f7bd6a0c6b358a7ec772dcaabf63b6942d68ad0d3ae685f7fac64f0`.
- `checkpoints/best_cer.pth` & `best_wer.pth` (ep 256):
  `273c6895fd3182706136c074c4170405bd2d56817bb22d85d7d29563488848d2`.

**ScaDS.AI `v2` Linguistic Unigram WI (`linguistic_unigram_v2_wi`, 300/300 epochs):**

- Metrics [train_20261217052702.json](../../results/thesis/onhw/scadsai_v2/linguistic_unigram_v2_wi/0/train_20261217052702.json):
  SHA-256 `8de96149229ab9bad7310034b11813ef2be894ca57f6c447dfd09c019b001a3d`.
- Config [train_20261217052702.yaml](../../results/thesis/onhw/scadsai_v2/linguistic_unigram_v2_wi/0/train_20261217052702.yaml):
  SHA-256 `f70c1a8a77ea90befabc7e58100ea93a692c7a6ff1a8db3219e3096f67288c01`.
- Log [train_20261217052702.log](../../results/thesis/onhw/scadsai_v2/linguistic_unigram_v2_wi/0/train_20261217052702.log):
  SHA-256 `7fa3dd74c568e26633171c31afbf084fdfd6898f5c62cee88c8d554ca6a84f0f`.
- Predictions `train_preds_20261217052702.json`:
  SHA-256 `802834c269dcea154413d3dc3cb3facd6e337fbeafc3f474bfa852db1db6f7cc`.
- `checkpoints/best_cer.pth` (ep 221): `a5924bfd90d5018bcfd269d369a9578910a81c71ada64c79c81a147d75112ee2`.
- `checkpoints/best_wer.pth` (ep 294): `f7126b22a407b95915fa19ce8addd7ca3501047341d914c1723593fba1588eef`.

---
## 2026-12-16 — OnHW fold-0 ScaDS.AI `v2` 205-class Bigram WI results

Completed both B0-matched OnHW-Words500 WI/RH fold-0 ScaDS.AI `v2` 205-class
Bigram runs (`bigram_handwriting_wi.yaml`, `bigram_linguistic_wi.yaml`;
`BLConv-B + BiLSTM-B + CTC`, raw 13-channel IMU, seed 42, batch size 64, 300
epochs, greedy `tokenizer: bigram`, `PYTHONHASHSEED=42`, `MPLBACKEND=Agg`),
bringing the `ScaDS.AI v2` fold-0 suite to **8/12 complete**. Both runs
completed all `300` epochs (`0..299`, zero missing epochs).

**Metric rule:** CER and WER are reported from the **same epoch**, selected by
lowest validation CER (earliest epoch on a tie). Independently selected best
WER matched the best-CER epoch on both runs.

| Split | Condition | Classes | Train c/tok (used) | CER (%) | WER at best-CER ep (%) | Best-CER ep | Indep. best WER (%) (ep) | Final ep-299 CER / WER (%) |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| WI/RH f0 | B0 Character ref (`cv_workstation/0`) | 60 | 1.0000 | 15.6041 | 28.2880 | 244 | 27.9478 (269) | — |
| WI/RH f0 | `v1` Linguistic Bigram ref (`K=85`) | 145 | 1.4712 (85/85) | 16.1062 | 25.6047 | 252 | 25.2834 (254) | 16.4906 / 25.7370 |
| WI/RH f0 | `v1` Handwriting Bigram ref (`K=85`) | 145 | 1.2860 (72/85) | 16.3902 | 25.8125 | 281 | 25.7370 (287) | 16.4595 / 25.8503 |
| WI/RH f0 | ScaDS.AI `v2` Linguistic Bigram (`K=145`) | 205 | 1.5571 (138/145) | [16.2205](../../results/thesis/onhw/scadsai_v2/linguistic_bigram_v2_wi/0/train_20261216192926.json) | **25.2079** | 287 | **25.2079 (287)** | 16.3313 / 25.4346 |
| WI/RH f0 | **ScaDS.AI `v2` Handwriting Bigram (`K=145`)** | 205 | 1.3670 (110/145) | **[15.8396](../../results/thesis/onhw/scadsai_v2/handwriting_bigram_v2_wi/0/train_20261215205323.json)** | 25.7181 | 275 | 25.7181 (275) | 16.2932 / 26.2472 |

### Observations (`v2` Bigram WI fold 0)

- **Handwriting flips WI CER in `v2`:** Whereas `v1` Handwriting Bigram trailed Linguistic Bigram on WI (`16.3902%` vs. `16.1062%`), `v2` Handwriting Bigram (`15.8396%`) **beats `v2` Linguistic Bigram (`16.2205%`) by −0.3809 CER points** and sets the lowest subword CER on OnHW WI fold 0 so far (within `+0.2355` of `B0 Character`).
- **WER on fixed-vocabulary WI:** Linguistic Bigram keeps a **−0.5102 WER** edge (`25.2079%` vs. `25.7181%`), consistent with its higher compression (`1.5571` vs. `1.3670` c/tok) aiding whole-word memorization on OnHW WI's repeated 500-word vocabulary. Both cut WI WER by `2.57–3.08` points below `B0 Character` (`28.2880%`).
- **Pending:** Remaining `4` `v2` WI runs (`bpe_*_wi.yaml`, `unigram_*_wi.yaml`).

### Reproducibility identifiers (`v2` Bigram WI runs)

**ScaDS.AI `v2` Handwriting Bigram WI (`handwriting_bigram_v2_wi`, 300/300 epochs):**

- Metrics [train_20261215205323.json](../../results/thesis/onhw/scadsai_v2/handwriting_bigram_v2_wi/0/train_20261215205323.json):
  SHA-256 `dbd9ad027366352710b66e9128f502e059abd6c188115e37c444dcfaf7262ac4`.
- Config [train_20261215205323.yaml](../../results/thesis/onhw/scadsai_v2/handwriting_bigram_v2_wi/0/train_20261215205323.yaml):
  SHA-256 `cb995a663b2263c7d2e1c1893bb7c147b8208b4da7a117a01096c88116554f02`.
- Log [train_20261215205323.log](../../results/thesis/onhw/scadsai_v2/handwriting_bigram_v2_wi/0/train_20261215205323.log):
  SHA-256 `9b923b9264afe8670a75a522528af429449179d8169b42e3e74e458df4f9e130`.
- Predictions `train_preds_20261215205323.json`:
  SHA-256 `41c75d2039fcc6a46c3e3f885319b01c214e4fe053ff0d56635e54b9cde3b932`.
- `checkpoints/best_cer.pth` & `best_wer.pth` (ep 275):
  `3e072e1b19963ac2b0a164b0510bd58c01ff5cf0583542637c93640a3612ddbd`.

**ScaDS.AI `v2` Linguistic Bigram WI (`linguistic_bigram_v2_wi`, 300/300 epochs):**

- Metrics [train_20261216192926.json](../../results/thesis/onhw/scadsai_v2/linguistic_bigram_v2_wi/0/train_20261216192926.json):
  SHA-256 `48bed15db3009c41233c685011a3662749d67557291995c402146a94b266f61a`.
- Config [train_20261216192926.yaml](../../results/thesis/onhw/scadsai_v2/linguistic_bigram_v2_wi/0/train_20261216192926.yaml):
  SHA-256 `f070a8de46412922e5ef10691c80c647cc01179f191c623bb44ba2ca4cb81110`.
- Log [train_20261216192926.log](../../results/thesis/onhw/scadsai_v2/linguistic_bigram_v2_wi/0/train_20261216192926.log):
  SHA-256 `78603ddfbbd825cbd08d006f7d8faef981d0ddba91bdc6557e147f4d43eb7267`.
- Predictions `train_preds_20261216192926.json`:
  SHA-256 `1014151e5ea794ea6a38c804899b4c5d192de4814625a2312a4d62844c5a2de1`.
- `checkpoints/best_cer.pth` & `best_wer.pth` (ep 287):
  `491575f025f04f66bf799f5a3e6ec25c7f65d86f44106489648cc00a9ea0ab70`.

---
## 2026-12-15 — OnHW fold-0 ScaDS.AI `v2` WD suite complete (Bigram 205, Unigram 117, BPE 205)

Completed the remaining four B0-matched OnHW-Words500 WD/RH fold-0 ScaDS.AI
`v2` runs (`unigram_handwriting_wd.yaml`, `unigram_linguistic_wd.yaml`,
`bigram_handwriting_wd.yaml`, `bigram_linguistic_wd.yaml`; `BLConv-B + BiLSTM-B
+ CTC`, raw 13-channel IMU, seed 42, batch size 64, 300 epochs, `PYTHONHASHSEED=42`,
`MPLBACKEND=Agg`), completing **6/6 WD runs** (`6/12` total `v2` fold-0 suite).
Every run completed all `300` epochs (`0..299`, zero missing epochs).

**Metric rule:** CER and WER are reported from the **same epoch**, selected by
lowest validation CER (earliest epoch on a tie). Independently selected best
WER is listed separately.

| Split | Condition | Classes | Train c/tok (used, len≥3) | CER (%) | WER at best-CER ep (%) | Best-CER ep | Indep. best WER (%) (ep) | Final ep-299 CER / WER (%) |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| WD/RH f0 | B0 Character ref (`cv_workstation/0`) | 60 | 1.0000 (0, 0) | 12.4899 | 35.5639 | 259 | 35.4051 (271) | — |
| WD/RH f0 | ScaDS.AI `v2` Linguistic Bigram (`K=145`) | 205 | 1.5614 (138/145, 0) | [20.5525](../../results/thesis/onhw/scadsai_v2/linguistic_bigram_v2_wd/0/train_20261215183631.json) | 41.7792 | 280 | 41.6998 (287) | 20.6506 / 41.8189 |
| WD/RH f0 | **ScaDS.AI `v2` Handwriting Bigram (`K=145`)** | 205 | 1.3680 (108/145, 0) | **[18.0566](../../results/thesis/onhw/scadsai_v2/handwriting_bigram_v2_wd/0/train_20261215165510.json)** | **40.0318** | 274 | **40.0318 (274)** | 18.1021 / 40.2105 |
| WD/RH f0 | ScaDS.AI `v2` Linguistic BPE (`K=145`) | 205 | 1.4462 (93/145, 76) | **[17.1171](../../results/thesis/onhw/scadsai_v2/linguistic_bpe_v2_wd/0/train_20261214204844.json)** | 41.3820 | 243 | 41.1438 (280) | 17.2573 / 41.3820 |
| WD/RH f0 | ScaDS.AI `v2` Handwriting BPE (`K=145`) | 205 | 1.4063 (96/145, 81) | [19.0732](../../results/thesis/onhw/scadsai_v2/handwriting_bpe_v2_wd/0/train_20261214190143.json) | **40.8261** | 272 | **40.5679 (234)** | 19.2239 / 41.1835 |
| WD/RH f0 | **ScaDS.AI `v2` Linguistic Unigram (`K=145`)** | 117 | 1.2740 (43/57, 30) | **[15.6448](../../results/thesis/onhw/scadsai_v2/linguistic_unigram_v2_wd/0/train_20261215150310.json)** | **38.9396** | 279 | **38.8006 (280)** | 15.7570 / 38.9198 |
| WD/RH f0 | ScaDS.AI `v2` Handwriting Unigram (`K=145`) | 117 | 1.2228 (42/57, 16) | [16.2127](../../results/thesis/onhw/scadsai_v2/handwriting_unigram_v2_wd/0/train_20261215132231.json) | 40.1906 | 289 | 40.1311 (291) | 16.2408 / 40.1906 |

### Observations (`v2` WD suite complete)

- **Bigram WD (`205` classes):** Handwriting Bigram beats Linguistic Bigram
  decisively on both metrics (**−2.4959 CER / −1.7474 WER**; `18.0566% /
  40.0318%` vs. `20.5525% / 41.7792%`) and edges out `v1` 145-class Handwriting
  Bigram (`18.0776% / 40.2899%`). Crucially, `v2` Bigram has `0` pieces longer
  than 2 characters and did *not* suffer the `v2` BPE CER spike (`18.06%` vs.
  `19.07%`), supporting the finding that `v2` BPE's `81` multi-character tokens
  (`len >= 3`) drove its CER penalty (`2.65` edits/wrong word vs. `2.30` in `v1`).
- **Unigram WD (`117` classes):** Keeping `en, er, ch, de, te, au, ge`
  improved `v2` Handwriting Unigram by **−1.1989 CER** over `v1` (`17.4116% ->
  16.2127%`) and narrowed the CER gap against Linguistic Unigram **4×** (`+2.3522`
  in `v1` → `+0.5679` in `v2`), though Linguistic Unigram still leads
  (`15.6448% / 38.9396%`).
- **Pending:** All 6 WI fold-0 runs (`*_wi.yaml`), matched compression/drawn
  controls on ScaDS.AI WD, and 5-fold CV (folds `1..4`).

### Reproducibility identifiers (`v2` Bigram & Unigram WD runs)

**ScaDS.AI `v2` Handwriting Bigram WD (`handwriting_bigram_v2_wd`, 300/300 epochs):**

- Metrics [train_20261215165510.json](../../results/thesis/onhw/scadsai_v2/handwriting_bigram_v2_wd/0/train_20261215165510.json):
  SHA-256 `6122944a1a4cff8d8a92e41943dfbfb33f33903262e8bac306c6312321e5fc66`.
- Config [train_20261215165510.yaml](../../results/thesis/onhw/scadsai_v2/handwriting_bigram_v2_wd/0/train_20261215165510.yaml):
  SHA-256 `d60c510913ba2b92384f465c52306401634299c694be850cdd12fd84d57a7a03`.
- Log [train_20261215165510.log](../../results/thesis/onhw/scadsai_v2/handwriting_bigram_v2_wd/0/train_20261215165510.log):
  SHA-256 `0e951485e96f1757a07d23949bb89b61e966e0aab018dea07f8b29db593a03ea`.
- Predictions `train_preds_20261215165510.json`:
  SHA-256 `c5c33bf10ba43ea47e355469b4130463b5ea5c62b814c8ac79f7b40f4b013896`.
- `checkpoints/best_cer.pth` & `best_wer.pth` (ep 274):
  `e0e06895b6d7c4c7d2d41c5137697c4630538f2e713d911aa0d35f75b2ca8da2`.

**ScaDS.AI `v2` Linguistic Bigram WD (`linguistic_bigram_v2_wd`, 300/300 epochs):**

- Metrics [train_20261215183631.json](../../results/thesis/onhw/scadsai_v2/linguistic_bigram_v2_wd/0/train_20261215183631.json):
  SHA-256 `1636a370067b47f3ffab49bd9dd930b78f74866fc200d641db91f7a8ae0ad13e`.
- Config [train_20261215183631.yaml](../../results/thesis/onhw/scadsai_v2/linguistic_bigram_v2_wd/0/train_20261215183631.yaml):
  SHA-256 `bbb44359c60525786304f0170c4d8801d3bfebb73ad5542b453e38e037b8e95b`.
- Log [train_20261215183631.log](../../results/thesis/onhw/scadsai_v2/linguistic_bigram_v2_wd/0/train_20261215183631.log):
  SHA-256 `157796ba592300628442723f61554fe2665175000494680b994c052442c96c21`.
- Predictions `train_preds_20261215183631.json`:
  SHA-256 `b52484acf869db56e4067d9767aa1da9a7c9b90d09dd56ca742c05c884da96bc`.
- `checkpoints/best_cer.pth` (ep 280): `0744671d072e26c813422a4fd225ef05bdcb51317a8bac303e2777cecbd87dbd`.
- `checkpoints/best_wer.pth` (ep 287): `61d8f567bc054e621a1b78da9d02c3d96386d0239ba1dba46d2d0070f92ab78a`.

**ScaDS.AI `v2` Handwriting Unigram WD (`handwriting_unigram_v2_wd`, 300/300 epochs):**

- Metrics [train_20261215132231.json](../../results/thesis/onhw/scadsai_v2/handwriting_unigram_v2_wd/0/train_20261215132231.json):
  SHA-256 `27c4ebd949b59d5758690666e1edf2cdd6aabcd9e118581f5dcfcbc879f37a68`.
- Config [train_20261215132231.yaml](../../results/thesis/onhw/scadsai_v2/handwriting_unigram_v2_wd/0/train_20261215132231.yaml):
  SHA-256 `bd18ad63a261acbffc376d17c49597d11b50670cd5c68ba239d028e89d37bc26`.
- Log [train_20261215132231.log](../../results/thesis/onhw/scadsai_v2/handwriting_unigram_v2_wd/0/train_20261215132231.log):
  SHA-256 `928dd37a97dce1cb5f2bfdb54ce32482c91ab02c4caa8f2cf1d8af2b689c09c6`.
- Predictions `train_preds_20261215132231.json`:
  SHA-256 `d2d0c1da4c0083f8013b0df83d2c8f19fb985f71c2afe59cf22cfabea1193395`.
- `checkpoints/best_cer.pth` (ep 289): `ec472d6533061d7882cfbff9e3f229c88ac88aa28e2c5061ebf3ee4f993c7609`.
- `checkpoints/best_wer.pth` (ep 291): `5604bd5d8fbc9005c93d52313b78092f5165d4b2142c7b05235734d3f72c0e37`.

**ScaDS.AI `v2` Linguistic Unigram WD (`linguistic_unigram_v2_wd`, 300/300 epochs):**

- Metrics [train_20261215150310.json](../../results/thesis/onhw/scadsai_v2/linguistic_unigram_v2_wd/0/train_20261215150310.json):
  SHA-256 `36e8125e629780e3fdfab69f3764e7999079b89459ec98af2b7e97fd70ddd635`.
- Config [train_20261215150310.yaml](../../results/thesis/onhw/scadsai_v2/linguistic_unigram_v2_wd/0/train_20261215150310.yaml):
  SHA-256 `52806ce72a116721afccbeefe6e7cf674c174767050f4d1ca3b54a318b5f33e5`.
- Log [train_20261215150310.log](../../results/thesis/onhw/scadsai_v2/linguistic_unigram_v2_wd/0/train_20261215150310.log):
  SHA-256 `028353286214a17d5fdba329a06d15ee382dc0a9dad98e883044b79493ecd806`.
- Predictions `train_preds_20261215150310.json`:
  SHA-256 `1007cabe4baf677fc4be5a5c525458c1b1449ae39e48cf9860c3cb84440d708a`.
- `checkpoints/best_cer.pth` (ep 279): `b5b69b68f21b5819af5890578df8ab1f44e5856cb6bd0875a6f66e5f368af78c`.
- `checkpoints/best_wer.pth` (ep 280): `3a9a5f91c65b143a40dfd3481704d635d2e92728021b30e6a97e061ca95dd5c5`.

---
## 2026-12-14 — OnHW fold-0 ScaDS.AI `v2` 205-class BPE WD results

Completed both B0-matched OnHW-Words500 WD/RH fold-0 ScaDS.AI `v2` 205-class
BPE runs (`bpe_handwriting_wd.yaml`, `bpe_linguistic_wd.yaml`; `BLConv-B +
BiLSTM-B + CTC`, raw 13-channel IMU, seed 42, batch size 64, 300 epochs,
`tokenizer: bpe`, `PYTHONHASHSEED=42`, `MPLBACKEND=Agg`). Both runs completed
all `300` epochs (`0..299`, zero missing epochs).

**Metric rule:** CER and WER are reported from the **same epoch**, selected by
lowest validation CER (earliest epoch on a tie). Independently selected best
WER is listed separately.

| Split | Condition | Classes | Train c/tok (used, len≥3) | CER (%) | WER at best-CER ep (%) | Best-CER ep | Indep. best WER (%) (ep) | Final ep-299 CER / WER (%) |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| WD/RH f0 | B0 Character ref (`cv_workstation/0`) | 60 | 1.0000 (0, 0) | 12.4899 | 35.5639 | 259 | 35.4051 (271) | — |
| WD/RH f0 | `v1` Linguistic BPE ref (`K=85`) | 145 | 1.4213 (73/85, 33) | 17.8427 | 40.8459 | 280 | 40.6871 (282) | 18.0250 / 41.0048 |
| WD/RH f0 | `v1` Handwriting BPE ref (`K=85`) | 145 | 1.3136 (65/85, 44) | 16.2267 | 40.0318 | 281 | 39.9126 (277) | 16.2898 / 40.0318 |
| WD/RH f0 | ScaDS.AI `v2` Linguistic BPE (`K=145`) | 205 | 1.4462 (93/145, 76) | **[17.1171](../../results/thesis/onhw/scadsai_v2/linguistic_bpe_v2_wd/0/train_20261214204844.json)** | 41.3820 | 243 | 41.1438 (280) | 17.2573 / 41.3820 |
| WD/RH f0 | **ScaDS.AI `v2` Handwriting BPE (`K=145`)** | 205 | 1.4063 (96/145, 81) | [19.0732](../../results/thesis/onhw/scadsai_v2/handwriting_bpe_v2_wd/0/train_20261214190143.json) | **40.8261** | 272 | **40.5679 (234)** | 19.2239 / 41.1835 |

### Observations (`v2` BPE WD fold 0 — mixed result)

- **WER vs. CER split:** At `205` classes with nearly matched compression
  (`1.4063` vs. `1.4462` c/tok), `ScaDS.AI v2` Handwriting BPE still beats
  Linguistic BPE on **WER by −0.5559 points** (`40.8261%` vs. `41.3820%`;
  **−0.5759** on independent best WER, `40.5679%` vs. `41.1438%`), meaning it
  recognizes more complete unseen German words exactly. However, Linguistic BPE
  beats Handwriting BPE on **CER by −1.9561 points** (`17.1171%` vs.
  `19.0732%`).
- **Comparison with `v1` (`145` classes):** Both `v2` 205-class BPE models
  underperform `v1` Handwriting BPE (`16.2267% / 40.0318%`) on OnHW WD fold 0,
  pointing to two candidate mechanisms to test in error analysis: (1) growing
  the CTC softmax from `145` to `205` classes on OnHW-Words500's limited
  unseen-word training set (`81` pieces of `len >= 3` in `v2` HW BPE vs. `44`
  in `v1`), where a single dropped or substituted long subword causes 3–5
  character edits (spiking CER while only counting one word error), and (2) the
  `v1` BPE CER gap being partially helped by lower compression (`1.3136` vs.
  `1.4213`).
- Single-fold development result only; remaining `10` `v2` fold-0 runs
  (Unigram, Bigram, and BPE WI) are pending.

### Reproducibility identifiers (completed 300-epoch `v2` BPE WD runs)

**ScaDS.AI `v2` Handwriting BPE WD (`handwriting_bpe_v2_wd`, 300/300 epochs):**

- Metrics [train_20261214190143.json](../../results/thesis/onhw/scadsai_v2/handwriting_bpe_v2_wd/0/train_20261214190143.json):
  SHA-256 `6133b77e975eea1d3237646f167897ab6c3e4575f30c326ed9a60dbeda6024d8`.
- Config [train_20261214190143.yaml](../../results/thesis/onhw/scadsai_v2/handwriting_bpe_v2_wd/0/train_20261214190143.yaml):
  SHA-256 `6a264a50570c984e81414aae0f23bcb15534c933ff33b889aea7d5a38a09c14b`.
- Log [train_20261214190143.log](../../results/thesis/onhw/scadsai_v2/handwriting_bpe_v2_wd/0/train_20261214190143.log):
  SHA-256 `2f679b5df19d5864af731ba21952e062df32da1b380565a3f6583defb3657a92`.
- Predictions `train_preds_20261214190143.json`:
  SHA-256 `e5db41c4126c01f5d656c6cb5dfac94af5f946cd1b677e715f9d114af5ac07b2`.
- `checkpoints/best_cer.pth` (ep 272): `2464364ed07e42cbde604d8048c8a23e0904194b652c3c59a0af6ddfcea7519e`.
- `checkpoints/best_wer.pth` (ep 234): `791fb00d5fa324af4563405bfafc0953319129f08d3f4b7792eae8362e8590c0`.

**ScaDS.AI `v2` Linguistic BPE WD (`linguistic_bpe_v2_wd`, 300/300 epochs):**

- Metrics [train_20261214204844.json](../../results/thesis/onhw/scadsai_v2/linguistic_bpe_v2_wd/0/train_20261214204844.json):
  SHA-256 `dd501c88c99423008df139faaf4f5cd300dfb63a7859abd3b0c3177cb9cbed8e`.
- Config [train_20261214204844.yaml](../../results/thesis/onhw/scadsai_v2/linguistic_bpe_v2_wd/0/train_20261214204844.yaml):
  SHA-256 `447f87f06f9012c6d5fcfe841bd9a63f22e667ac6fcac4fccfe62d8b130254aa`.
- Log [train_20261214204844.log](../../results/thesis/onhw/scadsai_v2/linguistic_bpe_v2_wd/0/train_20261214204844.log):
  SHA-256 `fd8aa1c43eeeeacec40ac4729ddf85cb5fe2c90729e97c010428aecd0c8e8c08`.
- Predictions `train_preds_20261214204844.json`:
  SHA-256 `8077baa2202da819f9d457f7016d0a9669130a1e2e6c850cdf093c46bdf464ed`.
- `checkpoints/best_cer.pth` (ep 243): `758dbc2d0ea98cc4e69e5b69850eb05153f77e75f79c3496a5698eae4e939a51`.
- `checkpoints/best_wer.pth` (ep 280): `9f32b2d351b4678b1aa06db630a3adc5263c0c7ced7bab5bf7f6e7e695fd6da2`.

---
## 2026-12-13 — ScaDS.AI-finetuned German DTLR (step 9,000), unseen DHSD validation, and frozen ScaDS.AI v2 tokenizer suite (`K = 145`)

Adapted IAM `checkpoint1799.pth` to modern German prose on a deterministic 80/20
page-disjoint split of the `4,858` clean ScaDS.AI lines (`3,847` train / `296`
pages, `1,011` val / `74` pages; `test` empty; `166 -> 167` classes appending
`ß`; `batch_size = 4`, `800×1333`, `1,000` head + `9,000` network updates on
Colab T4), validated the best checkpoint (`step 9,000`) on all `200` completely
unseen DHSD human-labeled images (`2,781` boundaries), extracted
[scadsai_connectivity_v2.json.gz](../../artifacts/evidence/scadsai/scadsai_connectivity_v2.json.gz),
and froze six matched `v2` OnHW tokenizers (`K = 145`) plus twelve B0-matched
fold-0 configs under [D028](../DECISIONS.md#d028--upgrade-german-construction-to-scadsai-finetuned-dtlr-v2-evidence-k--145).
No `v2` OnHW GPU recognition training has been started yet.

### 1. Held-out ScaDS.AI DTLR adaptation (`1,011` lines / `74` unseen pages)

- Saved checkpoint: `/home/artellisys/dtlr-weights/finetuned/ScaDS_AI/scads_pilot_v1/best_model_only.pth` (`180 MB`, SHA-256 `91c7a3d83e10affbdd0048938e7488b6734682fc3a6f0a70f17a6edc0ea47b81`, source `step_009000.pth` SHA-256 `126427ea...`).
- **Native IAM baseline:** CER `25.7418%`, WER `75.0201%`, `0/610` German special-letter exact matches.
- **ScaDS.AI-finetuned (step `9,000` best; step `10,000` plateaued at `9.28% / 37.56%`):** CER **`9.1817%`**, WER **`37.4296%`**, lowercase `ä/ö/ü/ß` exact matches **`421/591` (`71.2%`)** (`ä: 176/228`, `ö: 79/109`, `ü: 146/201`, `ß: 20/53`).

### 2. Unseen external DHSD human-join validation (`200` images, `2,781` boundaries)

Output: `DTLR/outputs/dhsd_manual_join_scads_dtlr_validation_20261213/summary.json`.

| Subset (`dominant-core-v3`) | Zero-shot IAM (`v1`) Cov / Acc / κ | **ScaDS.AI-finetuned (`step 9,000`) Cov / Acc / κ** |
| --- | --- | --- |
| All exact-aligned (`2,763` clear) | `1,499` (`54.3%`) / `90.39%` / `0.7475` (`0` non-ASCII) | **`1,997` (`72.3%`) / `90.44%` / `0.7357` (`244` non-ASCII)** |
| ASCII exact-aligned (`2,089` clear) | `1,499` (`71.8%`) / `90.39%` / `0.7475` | **`1,753` (`83.9%`) / `89.79%` / `0.7327`** |
| Non-ASCII usable (`674` clear) | `598` (`88.7%`) / `91.30%` / `0.7019` | **`642` (`95.2%`) / `91.59%` / `0.7060`** |
| All clear usable (`2,763` clear) | `2,569` (`93.0%`) / `90.00%` / `0.7311` | **`2,636` (`95.4%`) / `90.06%` / `0.7320`** |
| Pair ranking (`ascii_exact`, 46 pairs) | `r = 0.7815`, `ρ = 0.7147` (`10/14` top-14) | **`r = 0.8439`, `ρ = 0.7806` (`11/14` top-14)** |
| Pair ranking (`ascii_all_usable`, 46 pairs) | `r = 0.8788`, MAE `0.0593` (`11/14` top-14) | **`r = 0.8954`, MAE `0.0585` (`11/14` top-14)** |

### 3. Frozen `ScaDS.AI v2` evidence bundle & `K = 145` OnHW tokenizers

- Bundle: [artifacts/evidence/scadsai/scadsai_connectivity_v2.json.gz](../../artifacts/evidence/scadsai/scadsai_connectivity_v2.json.gz) (`671,884` bytes; compressed SHA-256 `5dc4f8868b9aa5325e279f8bde51aadefc177eafd429286d282d173740b87f3e`; decompressed `dde10bbd...`).
- Evidence jump (`v1 -> v2`): usable `91.63% -> 95.60%` (`164,514`), exact `63.49% -> 87.34%` (`150,289`, `36.70%` connected), usable-vs-exact bias `+3.64% -> +1.25%`, OnHW-alphabet pairs (`n_exact >= 20`) `397 -> 494` (incl. `0 -> 53` native `ä, ö, ü, ß` pairs).
- Built six matched tokenizers (`PYTHONHASHSEED=42`, `min_count = 20`, `K = 145`, `exact_rate >= 0.3709`, identical across folds `0..4`, zero OnHW label use; 0 round-trip failures, 0 blanks, 0 OOB across all 5 folds including greedy and DP for Bigram):

| Tokenizer | Classes | Subwords (len≥3) | Special (`ä,ö,ü,ß`) | WI f0 train c/tok (used) | WD f0 train c/tok (used) | `0.json` SHA-256 |
| --- | ---: | --- | ---: | --- | --- | --- |
| `handwriting/scadsai_bigram_v2` | 205 | 145 (0) | 14 | 1.3670 (110/145) | 1.3680 (108/145) | `7d2e5a03...` (`0.scores.json`: `de4d447d...`) |
| `linguistic/scadsai_bigram_v2` | 205 | 145 (0) | 2 | 1.5571 (138/145) | 1.5614 (138/145) | `a2af4bd7...` (`0.scores.json`: `8f3e650d...`) |
| `handwriting/scadsai_bpe_v2` | 205 | 145 (81) | 3 | 1.4030 (97/145) | 1.4063 (96/145) | `21c66ece...` |
| `linguistic/scadsai_bpe_v2` | 205 | 145 (76) | 4 | 1.4421 (93/145) | 1.4462 (93/145) | `bbaff6ac...` |
| `handwriting/scadsai_unigram_v2` | 117 | 57 (16) | 0 | 1.2271 (42/57) | 1.2228 (42/57) | `14748ab4...` |
| `linguistic/scadsai_unigram_v2` | 117 | 57 (30) | 1 | 1.2716 (43/57) | 1.2740 (43/57) | `dae1e458...` |

- Configs: [configs/thesis/onhw/scadsai_v2_subword_comparison/](../../configs/thesis/onhw/scadsai_v2_subword_comparison/) (12 B0-matched fold-0 YAMLs for Bigram, BPE, Unigram on WI and WD, all passing `load_configured_tokenizer` + `BaseModel` smoke checks).

---
## 2026-12-06 — Zero-shot IAM DTLR validation on 2,781 DHSD human joins and frozen ScaDS.AI German tokenizer suite

Merged `dhsd-image-evidence` into `handwriting-tokenizers-v1` (fast-forward to
`177c2cb`), validated zero-shot IAM DTLR + `dominant-core-v3` against all 2,781
manually labeled DHSD boundaries, extracted automatic German connectivity
evidence from 4,858 clean ScaDS.AI prose lines, and froze six matched OnHW
tokenizers (Bigram, BPE, Unigram) plus twelve B0-matched fold-0 recognition
configs under [D027](../DECISIONS.md#d027--automatic-german-construction-using-validated-scadsai-dtlr-evidence).
No OnHW GPU recognition training for ScaDS.AI has been started yet.

### 1. Human ground-truth validation of zero-shot IAM DTLR on 200 DHSD images

Ran `DTLR/poc/scripts/validate_dhsd_manual_joins.py` (`dtlr-poc` environment,
frozen `checkpoint1799.pth` SHA-256 `d076f127...`, strict load, `threshold=0.3`,
`nms=0.5`, `top_k=900`, seed 42) across all 200 manually annotated DHSD
training images (34.3 s GPU inference + 11.6 s `dominant-core-v3`, joining
2,781/2,781 letter boundaries with zero mismatches). Outputs:
`DTLR/outputs/dhsd_manual_join_dtlr_validation_20261206/summary.json` and
`error_contact_sheet.png`.

| Subset (`dominant-core-v3`) | Evaluated / Clear | Coverage | Accuracy | Precision | Recall | F1 | Cohen's κ | Human+ vs DTLR+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ASCII exact-aligned (`match`+`match`) | 1,499 / 2,089 | 71.8% | 90.39% | 82.93% | 79.54% | 0.8120 | 0.7475 | 26.1% vs 25.0% |
| ASCII all usable (incl. substitutions) | 1,971 / 2,089 | 94.3% | 89.60% | 82.88% | 78.45% | 0.8061 | 0.7351 | 27.6% vs 26.1% |
| Non-ASCII all usable (`ä, ö, ü, ß`) | 598 / 674 | 88.7% | 91.30% | 74.07% | 76.92% | 0.7547 | 0.7019 | 17.4% vs 18.1% |
| All clear usable | 2,569 / 2,763 | 93.0% | 90.00% | 81.35% | 78.21% | 0.7975 | 0.7311 | 25.2% vs 24.2% |

- **Connectivity method comparison on `ascii_exact`:** `dominant-core-v3`
  (90.39% acc, κ = 0.7475, 64 FPs) strongly beats rejected `box-intersection-v1`
  (53.06% acc, κ = 0.2259, 707 FPs) and outperforms rejected
  `exclusive-core-v2.1` (89.71% acc, κ = 0.7415, 97 FPs).
- **Pair-level ranking agreement (`min_manual >= 10, min_dtlr >= 5`):**
  `ascii_exact` (45 pairs): Pearson r = 0.7815, Spearman ρ = 0.7147 (top-14
  overlap 10/14); `ascii_all_usable` (46 pairs): Pearson r = 0.8788, Spearman
  ρ = 0.8535 (MAE 0.0593, top-14 overlap 11/14).

### 2. Full ScaDS.AI German evidence export (`scadsai_connectivity_v1.json.gz`)

- Script: `DTLR/poc/scripts/extract_scads_evidence.py` (10.9 min GPU inference +
  3.6 min `dominant-core-v3` evidence aggregation).
- Deterministic selection (no score-based cleaning): **4,858** exact-dimension
  clean German prose lines across **370 pages** (skipped: 971 dimension
  mismatches, 12 texts < 5 chars, 2 heights < 15 px).
- Frozen bundle:
  [artifacts/evidence/scadsai/scadsai_connectivity_v1.json.gz](../../artifacts/evidence/scadsai/scadsai_connectivity_v1.json.gz)
  (614,458 bytes; compressed SHA-256
  `eb2269f26058d4edf7d6660e533f9583445bb08d82ddca566236dd6823e4cdf2`;
  decompressed SHA-256
  `0ae2d487aadd913f177b4b0650cea75fa2f74335d31f8d3f6ff1e9f81f5e174f`).
- Evidence statistics: **172,077** total edges; **157,670** usable (91.6%,
  overall connected rate **37.61%**); **109,252** exact-aligned usable (63.5%,
  overall connected rate **35.16%**); **397** OnHW-alphabet letter pairs with
  `n_exact_alignment >= 20` (**521** with `n_usable >= 20`).
- Physical handwriting contrast among frequent pairs (`n_exact >= 200`): high
  connectivity on `er` (67%, n=5,207), `en` (66%, n=4,790), `tt` (65%), `au`
  (63%), `ch` (61%, n=3,108), `te` (59%), `ei` (59%, n=1,920) vs. low
  connectivity after `i` on `io` (6%), `it` (9%), `ic` (10%), `ie` (13%,
  n=1,968), `in` (14%, n=2,394).
- Cross-dataset check vs. DHSD 200-image human labels (46 shared ASCII pairs):
  Pearson r = 0.6541, Spearman ρ = 0.5604.

### 3. Frozen German ScaDS.AI tokenizers and OnHW fold-0 configs

Built six matched tokenizers (`PYTHONHASHSEED=42`, `min_count = 20`,
`exact_alignment_connected_rate >= 0.40` -> 85 allowed pairs, identical files
across folds `0..4`, zero OnHW label use). Every tokenizer passed exhaustive
encode/decode verification with **0 round-trip failures, 0 blank tokens, and 0
out-of-range tokens** across all OnHW WI and WD fold-0 labels (and all unique
words across all 5 folds; both greedy and DP verified for Bigram):

| Tokenizer | Classes | Subwords (len≥3) | WI f0 train c/tok (used) | WD f0 train c/tok (used) | `0.json` SHA-256 |
| --- | ---: | --- | --- | --- | --- |
| `handwriting/scadsai_bigram_v1` | 145 | 85 (0) | 1.2860 (72/85) | 1.2885 (71/85) | `976ba60d...` (`0.scores.json`: `9e574e48...`) |
| `linguistic/scadsai_bigram_v1` | 145 | 85 (0) | 1.4712 (85/85) | 1.4787 (85/85) | `c876fe26...` (`0.scores.json`: `d6e09582...`) |
| `handwriting/scadsai_bpe_v1` | 145 | 85 (44) | 1.3095 (65/85) | 1.3136 (65/85) | `6f35e20b...` |
| `linguistic/scadsai_bpe_v1` | 145 | 85 (33) | 1.4180 (73/85) | 1.4213 (73/85) | `dc087ef1...` |
| `handwriting/scadsai_unigram_v1` | 96 | 36 (8) | 1.1435 (25/36) | 1.1372 (25/36) | `d82c1dff...` |
| `linguistic/scadsai_unigram_v1` | 96 | 36 (23) | 1.2243 (25/36) | 1.2235 (25/36) | `f9137e0e...` |

- Configs: [configs/thesis/onhw/scadsai_subword_comparison/](../../configs/thesis/onhw/scadsai_subword_comparison/)
  (12 B0-matched fold-0 YAMLs for Bigram, BPE, Unigram on WI and WD).
- Verification: all 12 configs passed `load_configured_tokenizer` + `BaseModel`
  (`145 / 145 / 96` classes) + round-trip smoke check, and TVA's existing test
  suite passed (`PYTHONHASHSEED=42 python -m unittest discover -s tests`:
  79 tests OK, 3 skipped).

## 2026-12-07 — OnHW fold-0 ScaDS.AI 145-class Bigram results (WI and WD complete)

Ran the four B0-matched OnHW-Words500 right-handed fold-0 ScaDS.AI Bigram
conditions (`BLConv-B + BiLSTM-B + CTC`, raw 13-channel IMU, seed 42, batch
size 64, 300 epochs, greedy `tokenizer: bigram`, 145 output classes,
`PYTHONHASHSEED=42`, `MPLBACKEND=Agg`) from the working tree on branch
`handwriting-tokenizers-v1` (base commit `177c2cb` plus uncommitted frozen
ScaDS.AI evidence/tokenizers/configs from 2026-12-06). All four runs completed
all 300 epochs (`0..299`, zero missing epochs) without interruption.

**Metric rule:** CER and WER are reported from the **same epoch**, selected by
lowest validation CER (earliest epoch on a tie). Independently selected best
WER is listed separately.

### ScaDS.AI Bigram fold-0 validation results (145 classes, 300 epochs)

| Split | Condition | Classes | Train c/tok (used) | CER (%) | WER at best-CER ep (%) | Best-CER ep | Indep. best WER (%) (ep) | Final ep-299 CER / WER (%) |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| WI/RH f0 | B0 Character ref (`cv_workstation/0`) | 60 | 1.0000 | 15.6041 | 28.2880 | 244 | 27.9478 (269) | — |
| WI/RH f0 | ScaDS.AI Linguistic Bigram (`scadsai_bigram_v1`) | 145 | 1.4712 (85/85) | [16.1062](../../results/thesis/onhw/scadsai_v1/linguistic_bigram_v1_wi/0/train_20261206213100.json) | 25.6047 | 252 | 25.2834 (254) | 16.4906 / 25.7370 |
| WI/RH f0 | ScaDS.AI Handwriting Bigram (`scadsai_bigram_v1`) | 145 | 1.2860 (72/85) | [16.3902](../../results/thesis/onhw/scadsai_v1/handwriting_bigram_v1_wi/0/train_20261206194735.json) | 25.8125 | 281 | 25.7370 (287) | 16.4595 / 25.8503 |
| WD/RH f0 | B0 Character ref (`cv_workstation/0`) | 60 | 1.0000 | 12.4899 | 35.5639 | 259 | 35.4051 (271) | — |
| WD/RH f0 | ScaDS.AI Linguistic Bigram (`scadsai_bigram_v1`) | 145 | 1.4787 (85/85) | [21.3237](../../results/thesis/onhw/scadsai_v1/linguistic_bigram_v1_wd/0/train_20261207161617.json) | 42.0175 | 256 | 41.9778 (294) | 21.5480 / 42.0373 |
| WD/RH f0 | **ScaDS.AI Handwriting Bigram (`scadsai_bigram_v1`)** | 145 | 1.2885 (71/85) | [18.0776](../../results/thesis/onhw/scadsai_v1/handwriting_bigram_v1_wd/0/train_20261207143515.json) | **40.2899** | 293 | **40.2899 (291)** | 18.0916 / 40.2899 |

### Observations and caveats

- **WD/RH fold 0 (unseen German words):** ScaDS.AI Handwriting Bigram beats
  matched ScaDS.AI Linguistic Bigram decisively on both metrics: **−3.2461 CER
  points** (`18.0776%` vs. `21.3237%`) and **−1.7276 WER points** (`40.2899%`
  vs. `42.0175%`) at the best-CER checkpoint (**−1.6879 points** on independent
  best WER). Both 145-class models remain behind 60-class B0 Character on WD
  (+5.5877 CER / +4.7260 WER for handwriting; +8.8338 CER / +6.4536 WER for
  linguistic).
- **WI/RH fold 0 (unseen writers, repeated 500-word vocabulary):** ScaDS.AI
  Linguistic Bigram leads Handwriting Bigram slightly by **−0.2840 CER points**
  (`16.1062%` vs. `16.3902%`) and **−0.2078 WER points** (`25.6047%` vs.
  `25.8125%`; −0.4536 on independent best WER). Both 145-class Bigram models
  strongly improve WI WER over 60-class B0 Character (`28.2880%`) by −2.6833
  and −2.4755 points, consistent with higher compression helping closed-vocabulary
  memorization on OnHW WI.
- **Compression caveat:** `handwriting/scadsai_bigram_v1` compresses less than
  `linguistic/scadsai_bigram_v1` (`1.2885` vs. `1.4787` c/tok on WD; 71/85 vs.
  85/85 active bigrams). As on English ED, compression-matched / drawn controls
  and BPE/Unigram comparisons (where the compression gap is smaller) plus
  five-fold evaluation are required to isolate connectivity from compression.

### Reproducibility identifiers (completed 300-epoch runs)

**ScaDS.AI Handwriting Bigram WI (`handwriting_bigram_v1_wi`, 300/300 epochs):**

- Metrics [train_20261206194735.json](../../results/thesis/onhw/scadsai_v1/handwriting_bigram_v1_wi/0/train_20261206194735.json):
  SHA-256 `2e42a00d0f361096816fac6d7a145a4ca256fb98ccea5ffca7b9f0e7b5a8d106`.
- Config [train_20261206194735.yaml](../../results/thesis/onhw/scadsai_v1/handwriting_bigram_v1_wi/0/train_20261206194735.yaml):
  SHA-256 `a30836952483b4db2b321969bc802d8139a6b31ae719964fd589103646a7f8ef`.
- Log [train_20261206194735.log](../../results/thesis/onhw/scadsai_v1/handwriting_bigram_v1_wi/0/train_20261206194735.log):
  SHA-256 `4e3a97097c9e486c63cb4088b20781a9868cffe1292efa482b500ff6b3c5b035`.
- Predictions `train_preds_20261206194735.json`:
  SHA-256 `42916464241b9ba2dae9d8ba18b5cc5b34e084322c17800e5c7695ac30946349`.
- `checkpoints/best_cer.pth` (ep 281): `0d0dae75badc4b5b04549a175c98f1d33792b3a3230f73c00efd6ea5dd245cc5`.
- `checkpoints/best_wer.pth` (ep 287): `2d3deb6c1cc105b75975e8399382c23aca2d4a217b574faf9e5682195ce45334`.

**ScaDS.AI Linguistic Bigram WI (`linguistic_bigram_v1_wi`, 300/300 epochs):**

- Metrics [train_20261206213100.json](../../results/thesis/onhw/scadsai_v1/linguistic_bigram_v1_wi/0/train_20261206213100.json):
  SHA-256 `eb2477fc8c35f9099eb779b5e389c9072df0f60eadcec698fcfa3e0db2d453eb`.
- Config [train_20261206213100.yaml](../../results/thesis/onhw/scadsai_v1/linguistic_bigram_v1_wi/0/train_20261206213100.yaml):
  SHA-256 `2bcf07944488dd1a13f26e39a93ea835a364460ec46715809b3d03aa749538b9`.
- Log [train_20261206213100.log](../../results/thesis/onhw/scadsai_v1/linguistic_bigram_v1_wi/0/train_20261206213100.log):
  SHA-256 `13cf5269002b85aae4a0306bdbf7cd218c235973de20c278b0ed0b345e9f0ab0`.
- Predictions `train_preds_20261206213100.json`:
  SHA-256 `8486c4eddb5e3d21de666244fa7b6f42a67044292b17137787c33ac9a9659518`.
- `checkpoints/best_cer.pth` (ep 252): `2a4165356d6126390896de109ec74db5e6a669a989699063cbb8a1f4dcbd395d`.
- `checkpoints/best_wer.pth` (ep 254): `0596437b2ef7500ecbb6a9f0f41d50dae76b5f9c5b9d3bea1c2b894a5a00c240`.

**ScaDS.AI Handwriting Bigram WD (`handwriting_bigram_v1_wd`, 300/300 epochs):**

- Metrics [train_20261207143515.json](../../results/thesis/onhw/scadsai_v1/handwriting_bigram_v1_wd/0/train_20261207143515.json):
  SHA-256 `87a729e6fe0b01b2f08724d7b9b2c55076730aca371f624e31758097c164e7d9`.
- Config [train_20261207143515.yaml](../../results/thesis/onhw/scadsai_v1/handwriting_bigram_v1_wd/0/train_20261207143515.yaml):
  SHA-256 `9ae82aba13f1b547b576d5c440297e1f211d30f9d52043a3f607614d7476e1df`.
- Log [train_20261207143515.log](../../results/thesis/onhw/scadsai_v1/handwriting_bigram_v1_wd/0/train_20261207143515.log):
  SHA-256 `1a4eadeacc3e5e7b62afd35f83891c6eae92510d523ec9f6787cd4769947b11f`.
- Predictions `train_preds_20261207143515.json`:
  SHA-256 `c342e611f2858be1b9deb25d45d065c1f6cb4e73a1ae770d5b55239067597ed6`.
- `checkpoints/best_cer.pth` (ep 293): `e5d79db1753e965da2935d3ca2267cb6d67ea03fc068ba94ede7ed58db74480d`.
- `checkpoints/best_wer.pth` (ep 291): `17214a09a5211354ca3672ad18d0b92a70285501bae515f62266cb228efff755`.

**ScaDS.AI Linguistic Bigram WD (`linguistic_bigram_v1_wd`, 300/300 epochs):**

- Metrics [train_20261207161617.json](../../results/thesis/onhw/scadsai_v1/linguistic_bigram_v1_wd/0/train_20261207161617.json):
  SHA-256 `38c99abf5ef1efc23c67e148f0cfbfa6fa70accbbb5dcb4cf0c707585bbcfc94`.
- Config [train_20261207161617.yaml](../../results/thesis/onhw/scadsai_v1/linguistic_bigram_v1_wd/0/train_20261207161617.yaml):
  SHA-256 `34b1a270d4f39da32ba122c469a198d2123f62a22d498a71b780f36705ce5f04`.
- Log [train_20261207161617.log](../../results/thesis/onhw/scadsai_v1/linguistic_bigram_v1_wd/0/train_20261207161617.log):
  SHA-256 `4acb52fc013f14d63416627170bdc1b0ea3f5269b57bba1137fe0a2e86422de1`.
- Predictions `train_preds_20261207161617.json`:
  SHA-256 `f8c7204415e485d1961256973ec33e8cfd0b0841e3157f014b41a670879fcf25`.
- `checkpoints/best_cer.pth` (ep 256): `68cd341069839aa887e1816b7597304af1949284930906a19b4cefc722a23df9`.
- `checkpoints/best_wer.pth` (ep 294): `b1af3a924643640aa5ddaf98bd7148ee00d68fdeb217e42b5e55768237dbcb32`.

## 2026-12-08 — OnHW fold-0 ScaDS.AI 145-class BPE results (WI complete; WD pending)

Ran all four B0-matched OnHW-Words500 right-handed fold-0 ScaDS.AI 145-class
BPE conditions (`bpe_handwriting_{wi,wd}.yaml`, `bpe_linguistic_{wi,wd}.yaml`;
`BLConv-B + BiLSTM-B + CTC`, raw 13-channel IMU, seed 42, batch size 64,
300 epochs, `tokenizer: bpe`, `PYTHONHASHSEED=42`, `MPLBACKEND=Agg`; WI
completed 2026-12-08, WD completed 2026-12-09). All four runs completed all
300 epochs (`0..299`, zero missing epochs).

**Metric rule:** CER and WER are reported from the **same epoch**, selected by
lowest validation CER (earliest epoch on a tie).

| Split | Condition | Classes | Train c/tok (used) | CER (%) | WER at best-CER ep (%) | Best-CER ep | Indep. best WER (%) (ep) | Final ep-299 CER / WER (%) |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| WI/RH f0 | B0 Character ref (`cv_workstation/0`) | 60 | 1.0000 | 15.6041 | 28.2880 | 244 | 27.9478 (269) | — |
| WI/RH f0 | ScaDS.AI Linguistic BPE (`scadsai_bpe_v1`) | 145 | 1.4180 (73/85) | [16.8369](../../results/thesis/onhw/scadsai_v1/linguistic_bpe_v1_wi/0/train_20261208203601.json) | **26.8330** | 287 | **26.8330 (287)** | 16.8646 / 26.8896 |
| WI/RH f0 | **ScaDS.AI Handwriting BPE (`scadsai_bpe_v1`)** | 145 | 1.3095 (65/85) | [15.9400](../../results/thesis/onhw/scadsai_v1/handwriting_bpe_v1_wi/0/train_20261207212433.json) | 27.0975 | 275 | 27.0975 (275) | 16.2552 / 27.4376 |
| WD/RH f0 | B0 Character ref (`cv_workstation/0`) | 60 | 1.0000 | 12.4899 | 35.5639 | 259 | 35.4051 (271) | — |
| WD/RH f0 | ScaDS.AI Linguistic BPE (`scadsai_bpe_v1`) | 145 | 1.4213 (73/85) | [17.8427](../../results/thesis/onhw/scadsai_v1/linguistic_bpe_v1_wd/0/train_20261209145814.json) | 40.8459 | 280 | 40.6871 (282) | 18.0250 / 41.0048 |
| WD/RH f0 | **ScaDS.AI Handwriting BPE (`scadsai_bpe_v1`)** | 145 | 1.3136 (65/85) | [16.2267](../../results/thesis/onhw/scadsai_v1/handwriting_bpe_v1_wd/0/train_20261209131729.json) | **40.0318** | 281 | **39.9126 (277)** | 16.2898 / 40.0318 |

### Observations (WI and WD fold 0)

- **WD/RH fold 0 (unseen German words):** ScaDS.AI Handwriting BPE beats
  matched ScaDS.AI Linguistic BPE decisively on both metrics: **−1.6160 CER
  points** (`16.2267%` vs. `17.8427%`) and **−0.8141 WER points** (`40.0318%`
  vs. `40.8459%`) at the best-CER checkpoint (**−0.7745 points** on independent
  best WER, `39.9126%` vs. `40.6871%`). Both 145-class BPE models also
  outperform their 145-class Bigram counterparts on WD, while remaining behind
  60-class B0 Character (+3.7368 CER / +4.4679 WER for Handwriting BPE).
- **WI/RH fold 0 (unseen writers, repeated 500-word vocabulary):** ScaDS.AI
  Handwriting BPE beats matched Linguistic BPE by **−0.8969 CER points**
  (`15.9400%` vs. `16.8369%`)—the lowest subword CER on OnHW WI fold 0 so far
  (within +0.3359 CER of B0 Character)—while Linguistic BPE edges out WER by
  **−0.2645 WER points** (`26.8330%` vs. `27.0975%`; both improve over B0
  Character's `28.2880%` WER by −1.4550 and −1.1905 points). This mirrors the
  English ED BPE WI pattern.
- Single-fold development result only; Unigram WI/WD (96 classes),
  compression-matched controls, and five-fold evaluation remain pending.

### Reproducibility identifiers (completed 300-epoch BPE runs)

**ScaDS.AI Handwriting BPE WI (`handwriting_bpe_v1_wi`, 300/300 epochs):**

- Metrics [train_20261207212433.json](../../results/thesis/onhw/scadsai_v1/handwriting_bpe_v1_wi/0/train_20261207212433.json):
  SHA-256 `6f9d02a239af4b4db928a4bd3cfc836ae4c8da8aff341488ba2ea9b795e48463`.
- Config [train_20261207212433.yaml](../../results/thesis/onhw/scadsai_v1/handwriting_bpe_v1_wi/0/train_20261207212433.yaml):
  SHA-256 `6828e894ab162f28aa1883f36af60278bd5f8bc36034da7e8a3b1dab8a0cf06e`.
- Log [train_20261207212433.log](../../results/thesis/onhw/scadsai_v1/handwriting_bpe_v1_wi/0/train_20261207212433.log):
  SHA-256 `7b2b7c258a79e1f1348a5cac0fa3972830df9fe38612ec106e942df6e96531b8`.
- Predictions `train_preds_20261207212433.json`:
  SHA-256 `72e67959297e14852c11f65ebfb1e4202ffec2cd282dc58f4df214f3327fe817`.
- `checkpoints/best_cer.pth` (and `best_wer.pth`, ep 275):
  `cd0fbfd76d6b48ad1b4a6af1386307e935c34cd9ff57b343a9d61c527895916c`.

**ScaDS.AI Linguistic BPE WI (`linguistic_bpe_v1_wi`, 300/300 epochs):**

- Metrics [train_20261208203601.json](../../results/thesis/onhw/scadsai_v1/linguistic_bpe_v1_wi/0/train_20261208203601.json):
  SHA-256 `ed7481ad2a9509e93de3c8b007410e336e2d34627c92e4bfd5c2304cf6dc0368`.
- Config [train_20261208203601.yaml](../../results/thesis/onhw/scadsai_v1/linguistic_bpe_v1_wi/0/train_20261208203601.yaml):
  SHA-256 `185c0a09783ef3f5b6e4a7687767bc00dc36d8652f0474d88a1adf834e2277c3`.
- Log [train_20261208203601.log](../../results/thesis/onhw/scadsai_v1/linguistic_bpe_v1_wi/0/train_20261208203601.log):
  SHA-256 `57f87bf2a5276bac2d0f4506501091381a4a9f26204ffca3ae2b7c5bbde797d6`.
- Predictions `train_preds_20261208203601.json`:
  SHA-256 `4a1536835fa43bb5796418341ae71a2fa76bf4c19fefe1e9094dfc8e5f6bf784`.
- `checkpoints/best_cer.pth` (and `best_wer.pth`, ep 287):
  `066a05f1afbbcbb51ef1e9d6d299a7a977e2fad989c3a5774e7df4bc4da36466`.

**ScaDS.AI Handwriting BPE WD (`handwriting_bpe_v1_wd`, 300/300 epochs, completed 2026-12-09):**

- Metrics [train_20261209131729.json](../../results/thesis/onhw/scadsai_v1/handwriting_bpe_v1_wd/0/train_20261209131729.json):
  SHA-256 `763b9afff20a0dfd15034700c364e0a713dca801ae0b04133ae9659559dd7d0c`.
- Config [train_20261209131729.yaml](../../results/thesis/onhw/scadsai_v1/handwriting_bpe_v1_wd/0/train_20261209131729.yaml):
  SHA-256 `68ce522732e2066fe4035b516d693010fe7727539fcfb493215e378a228690c0`.
- Log [train_20261209131729.log](../../results/thesis/onhw/scadsai_v1/handwriting_bpe_v1_wd/0/train_20261209131729.log):
  SHA-256 `26f5dcef95a4d10b49d7b498e4cae814b45d96b632475ebc4769770f9976c1e0`.
- Predictions `train_preds_20261209131729.json`:
  SHA-256 `0925d0dab3102efbdeec1ccc2c04ab7bd95c2d0108de8f5524d8f9cd8e205388`.
- `checkpoints/best_cer.pth` (ep 281): `6152e9693a4792ca4910ee7fd3dc8a5ad94c9b603095c2d693937ac5d2f2234d`.
- `checkpoints/best_wer.pth` (ep 277): `64d9ea5bdb3d2f3b6dab36e66be414ddbe6c9b8c4b0307dd104207b36471ca4f`.

**ScaDS.AI Linguistic BPE WD (`linguistic_bpe_v1_wd`, 300/300 epochs, completed 2026-12-09):**

- Metrics [train_20261209145814.json](../../results/thesis/onhw/scadsai_v1/linguistic_bpe_v1_wd/0/train_20261209145814.json):
  SHA-256 `86ac7285a8b00b5e9e0415ebd80a277b0a5861f338864e515b437382dcec8d3d`.
- Config [train_20261209145814.yaml](../../results/thesis/onhw/scadsai_v1/linguistic_bpe_v1_wd/0/train_20261209145814.yaml):
  SHA-256 `05ead19118c185425a4c01692b28f7209c7060c9ba9937defed313691bb99e21`.
- Log [train_20261209145814.log](../../results/thesis/onhw/scadsai_v1/linguistic_bpe_v1_wd/0/train_20261209145814.log):
  SHA-256 `5b171cb280645f004dfdb3889394a4b2fd60b18e5fa4e0f63ca31e336a8cdaed`.
- Predictions `train_preds_20261209145814.json`:
  SHA-256 `5b40e043e509531d03c52fb746d9bf3a4735c92580eda0634725512dedf5dd76`.
- `checkpoints/best_cer.pth` (ep 280): `77d2b888434a51ce60a2ea83002d814bb83a19dfbddade7c1c4b1b1376253b06`.
- `checkpoints/best_wer.pth` (ep 282): `19ba963bcb2a66fb02568c92920235598310cc2cc75ad8bbc627e938febf2d7e`.

## 2026-12-10 — OnHW fold-0 ScaDS.AI 96-class Unigram results and complete 12-run summary

Ran all four B0-matched OnHW-Words500 right-handed fold-0 ScaDS.AI 96-class
Unigram conditions (`unigram_handwriting_{wi,wd}.yaml`,
`unigram_linguistic_{wi,wd}.yaml`; `BLConv-B + BiLSTM-B + CTC`, raw 13-channel
IMU, seed 42, batch size 64, 300 epochs, `tokenizer: unigram`,
`PYTHONHASHSEED=42`, `MPLBACKEND=Agg`). All four runs completed all 300 epochs
(`0..299`, zero missing epochs).

**Metric rule:** CER and WER are reported from the **same epoch**, selected by
lowest validation CER (earliest epoch on a tie).

### ScaDS.AI Unigram fold-0 validation results (96 classes, 300 epochs)

| Split | Condition | Classes | Train c/tok (used) | CER (%) | WER at best-CER ep (%) | Best-CER ep | Indep. best WER (%) (ep) | Final ep-299 CER / WER (%) |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| WI/RH f0 | B0 Character ref (`cv_workstation/0`) | 60 | 1.0000 | 15.6041 | 28.2880 | 244 | 27.9478 (269) | — |
| WI/RH f0 | **ScaDS.AI Linguistic Unigram (`scadsai_unigram_v1`)** | 96 | 1.2243 (25/36) | [16.1270](../../results/thesis/onhw/scadsai_v1/linguistic_unigram_v1_wi/0/train_20261209183204.json) | **27.0975** | 270 | **27.0030 (269)** | 16.2344 / 27.1353 |
| WI/RH f0 | ScaDS.AI Handwriting Unigram (`scadsai_unigram_v1`) | 96 | 1.1435 (25/36) | [16.2309](../../results/thesis/onhw/scadsai_v1/handwriting_unigram_v1_wi/0/train_20261209164907.json) | 27.1731 | 255 | 27.1731 (255) | 16.5218 / 27.6266 |
| WD/RH f0 | B0 Character ref (`cv_workstation/0`) | 60 | 1.0000 | 12.4899 | 35.5639 | 259 | 35.4051 (271) | — |
| WD/RH f0 | **ScaDS.AI Linguistic Unigram (`scadsai_unigram_v1`)** | 96 | 1.2235 (25/36) | [15.0594](../../results/thesis/onhw/scadsai_v1/linguistic_unigram_v1_wd/0/train_20261210161333.json) | **39.1183** | 273 | **39.1183 (273)** | 15.1576 / 39.1581 |
| WD/RH f0 | ScaDS.AI Handwriting Unigram (`scadsai_unigram_v1`) | 96 | 1.1372 (25/36) | [17.4116](../../results/thesis/onhw/scadsai_v1/handwriting_unigram_v1_wd/0/train_20261209205150.json) | 40.3495 | 247 | 39.2176 (279) | 17.4782 / 39.4162 |

### Complete 12-run ScaDS.AI OnHW fold-0 overview (300 epochs, same-checkpoint CER/WER at best-CER epoch)

| Tokenizer | Split | Classes | Linguistic CER (%) | Linguistic WER (%) | Handwriting CER (%) | Handwriting WER (%) | Delta HW − Ling (CER / WER) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Bigram | WD | 145 | 21.3237 | 42.0175 | **18.0776** | **40.2899** | **−3.2461 / −1.7276** |
| Bigram | WI | 145 | **16.1062** | **25.6047** | 16.3902 | 25.8125 | +0.2840 / +0.2078 |
| BPE | WD | 145 | 17.8427 | 40.8459 | **16.2267** | **40.0318** | **−1.6160 / −0.8141** |
| BPE | WI | 145 | 16.8369 | **26.8330** | **15.9400** | 27.0975 | **−0.8969** / +0.2645 |
| Unigram | WD | 96 | **15.0594** | **39.1183** | 17.4116 | 40.3495 | +2.3522 / +1.2312 |
| Unigram | WI | 96 | **16.1270** | **27.0975** | 16.2309 | 27.1731 | +0.1039 / +0.0756 |

*(Reference B0 Character, 60 classes: WD `12.4899%` CER / `35.5639%` WER; WI `15.6041%` CER / `28.2880%` WER.)*

### Observations and caveats (Unigram and overall 12-run picture)

- **Unigram WD (negative result for handwriting):** Linguistic Unigram beats
  Handwriting Unigram by **−2.3522 CER** (`15.0594%` vs. `17.4116%`) and
  **−1.2312 WER** at the best-CER checkpoint (`39.1183%` vs. `40.3495%`;
  independent best WER is nearly tied at `39.1183%` ep 273 vs. `39.2176%` ep
  279, +0.0993).
- **Unigram WI:** Near tie (+0.1039 CER / +0.0756 WER for handwriting); both
  beat B0 Character WER (`28.2880%`) by ~1.1–1.2 points.
- **Diagnostic clue for Unigram's failure on ScaDS.AI:** Inspecting
  `artifacts/tokenizers/onhw/handwriting/scadsai_unigram_v1/manifest.json`
  shows that when Hugging Face `UnigramTrainer` ran on heavily pre-cut modern
  German text (where it already collapsed from 145 requested classes to 96),
  it pruned away high-frequency connected German pairs such as **`en`** and
  **`ei`**, keeping only 8 multi-character pieces ≥ 3 letters vs. 23 in
  Linguistic Unigram (which retained `en, er, ein, ch, be, au, gen, ach, and`).
  In contrast, Bigram and BPE preserved those core connected pairs and beat
  their matched ScaDS.AI linguistic baselines on WD by **−3.25 CER / −1.73 WER**
  (Bigram) and **−1.62 CER / −0.81 WER** (BPE), plus **−0.90 CER** on BPE WI.
- Single-fold, single-seed development results only; compression-matched /
  drawn controls on ScaDS.AI and five-fold CV remain pending.

### Reproducibility identifiers (completed 300-epoch Unigram runs)

**ScaDS.AI Handwriting Unigram WI (`handwriting_unigram_v1_wi`, 300/300 epochs):**

- Metrics [train_20261209164907.json](../../results/thesis/onhw/scadsai_v1/handwriting_unigram_v1_wi/0/train_20261209164907.json):
  SHA-256 `f214039e68cb2fc1abd33623dab8b119a64b0cf2122f6f151f7536651b75a82c`.
- Config [train_20261209164907.yaml](../../results/thesis/onhw/scadsai_v1/handwriting_unigram_v1_wi/0/train_20261209164907.yaml):
  SHA-256 `771af538986b865cd38bf933e2467f9c6167d7b83118f11f1fd43bc344c03a1a`.
- Log [train_20261209164907.log](../../results/thesis/onhw/scadsai_v1/handwriting_unigram_v1_wi/0/train_20261209164907.log):
  SHA-256 `08731af98c569f92e4740abebfad2f29f433ea7833823a4b0ed05b35ad5fe85b`.
- Predictions `train_preds_20261209164907.json`:
  SHA-256 `7b565f809b93bbc9b7c519157e3d20b7832b05aeecd6a95ee380f31b7a7d8fec`.
- `checkpoints/best_cer.pth` (and `best_wer.pth`, ep 255):
  `f4e0c810e84a4ed31ced7761e8b7174b02133c4c4ce59eff499dff86f441b8cb`.

**ScaDS.AI Linguistic Unigram WI (`linguistic_unigram_v1_wi`, 300/300 epochs):**

- Metrics [train_20261209183204.json](../../results/thesis/onhw/scadsai_v1/linguistic_unigram_v1_wi/0/train_20261209183204.json):
  SHA-256 `86e9981fc14719853df09d081a26d39063c30e1fb963bbfe7008c6f9a9620e6a`.
- Config [train_20261209183204.yaml](../../results/thesis/onhw/scadsai_v1/linguistic_unigram_v1_wi/0/train_20261209183204.yaml):
  SHA-256 `f4ff506fde432c1646ab3d0c41f813c5a231a59088c75390dfeb61a1b916ff44`.
- Log [train_20261209183204.log](../../results/thesis/onhw/scadsai_v1/linguistic_unigram_v1_wi/0/train_20261209183204.log):
  SHA-256 `a9dd8293f2c931f9f22ec74d9c9aa92be4850c1224429c274a8c108931d545a7`.
- Predictions `train_preds_20261209183204.json`:
  SHA-256 `55a24ce7006c774dce6c7f8b4476d653bb51dd29799d45c8ffa950e1acd2c440`.
- `checkpoints/best_cer.pth` (ep 270): `11fea2ef4726f3e5dc0f1c851f6e7ab5b23db3847d5eefa15274c729a4926657`.
- `checkpoints/best_wer.pth` (ep 269): `f7b01c1405a2f62e7a5ed58bfb7ff98c16f392bb9394de064a6cfeadb5c43dc6`.

**ScaDS.AI Handwriting Unigram WD (`handwriting_unigram_v1_wd`, 300/300 epochs):**

- Metrics [train_20261209205150.json](../../results/thesis/onhw/scadsai_v1/handwriting_unigram_v1_wd/0/train_20261209205150.json):
  SHA-256 `796a6b0bb692e2dffbf4a0d38a347fb052d390a6d45176ef139e4ac253a98ff1`.
- Config [train_20261209205150.yaml](../../results/thesis/onhw/scadsai_v1/handwriting_unigram_v1_wd/0/train_20261209205150.yaml):
  SHA-256 `b449974aa102ea5fa4411a2e3b7200d544a6ae88d0d2307553ff030934fac7eb`.
- Log [train_20261209205150.log](../../results/thesis/onhw/scadsai_v1/handwriting_unigram_v1_wd/0/train_20261209205150.log):
  SHA-256 `0dc8c8667d6749957c8b4b8d58e10134cafa5031a0da18d8d320f5e0df902472`.
- Predictions `train_preds_20261209205150.json`:
  SHA-256 `e48c2067e0aad127e62ba72a3d63d5b3a3c179eed0e036f5d4a357a4541959ee`.
- `checkpoints/best_cer.pth` (ep 247): `c61784217a45c86244075b61dfe4a1d5c3f87047a2c7821e2add188ae210aa0e`.
- `checkpoints/best_wer.pth` (ep 279): `b1dd6761e32298a36ca3f2e84d68fa16b1d7b21d1cef8de5ce0b0bef35b04202`.

**ScaDS.AI Linguistic Unigram WD (`linguistic_unigram_v1_wd`, 300/300 epochs):**

- Metrics [train_20261210161333.json](../../results/thesis/onhw/scadsai_v1/linguistic_unigram_v1_wd/0/train_20261210161333.json):
  SHA-256 `c1ffdfbe0c50b98e266042b0521144634e5ebd0d74420a25448397a8238dfec6`.
- Config [train_20261210161333.yaml](../../results/thesis/onhw/scadsai_v1/linguistic_unigram_v1_wd/0/train_20261210161333.yaml):
  SHA-256 `7e4abacfdfb475d221e17bd57243ed6c40953e43fc95a10fda492e2664b98a53`.
- Log [train_20261210161333.log](../../results/thesis/onhw/scadsai_v1/linguistic_unigram_v1_wd/0/train_20261210161333.log):
  SHA-256 `7ac22e3a581869e414a382421192398abcc96d1bb39e3fc5e2e5062b7bebcb1a`.
- Predictions `train_preds_20261210161333.json`:
  SHA-256 `f48faadb998987a3157925fc1c0cb66275b390d6cb262ac65adc6efa5957e1b8`.
- `checkpoints/best_cer.pth` (and `best_wer.pth`, ep 273):
  `7629edc04b83407f765930a4d0ad202267b6f952324cd4b7065a0117b0732179`.

## 2026-11-21 — DHSD DTLR checkpoint diagnostic

The user requested trying DTLR on DHSD. Created and executed
[DHSD_DTLR_Check.ipynb](../../../DTLR/DHSD_DTLR_Check.ipynb) using the existing
WSL dtlr-poc kernel. This is an image-domain diagnostic, separate from the
OnHW IMU forced-alignment work. It does not change that method, its scores,
its tokenizer files or any recognition run.

**Data and fixed sample.** Local DHSD v1.0.0 root:
/mnt/c/Users/Ali/Downloads/DHSD-v1.0.0/nauman-riaz-DHSD-c64d620.
[Publisher record](https://doi.org/10.5281/zenodo.18743313), CC BY 4.0.
All 5,939 annotated images decode as 256x64 RGBA. All are opaque. The supplied
4,745 training and 1,194 test files are disjoint and cover the full CSV, but
all 37 writers occur in both sets: the supplied split is not writer-disjoint.
The checks establish structural validity, not transcript correctness.

Before inference, fix 12 random training images from sorted paths with seed 42.
Then add seven distinct training images, one for each äöüÄÖÜß, using the same
RNG and preferring writers not yet selected. There are 19 images from 18 writers:
12 random images from 11 writers; seven targeted images from seven additional
writers. No test image, prediction-based selection or later exclusion is used.
A source-only overview was inspected before predictions were reviewed. Some
crops are faint and possible case/punctuation differences remain. Labels are
unchanged; no independent human reference audit or corrected reference is claimed.

**Models and settings.** Strictly load the same three local checkpoints used
in the ScaDS diagnostic, with native alphabets and saved decoder layouts:

- German synthetic pretrained, epoch 20, 166 classes; SHA-256
  840c39a672539b7a6f45b758801d668f27d95ace4f93fc334b42f74cfd6351de.
- READ-finetuned, epoch 3043, 85 classes, saved single-linear decoder classifier;
  SHA-256 3b04f884ef527321df798325987ac34def2990237ad7a8d7cbe2db23676ddea8.
- IAM-finetuned, epoch 1799, 166 classes; SHA-256
  d076f1276d973c2e3a945238738174b4ce9ebc87257633832bf32be00e473b8f.

Use seed 42, batch one, score >0.3, NMS IoU 0.5, top-k 900, RGB conversion,
deterministic test resize (short side up to 800, long side up to 1333) and
ImageNet normalization. Do not crop, repair spelling, compose Unicode, replace
class IDs or remove unsupported characters. Existing monotonic edit alignment,
Otsu and dominant-core-v3 code is unchanged. There are 57 new forward passes
and 763 saved boxes: German 287, READ 153, IAM 323. This is ordinary DTLR
inference plus text alignment, not CTC forced alignment or model training.

**Unchanged supplied-label results:**

| Group | Model | Exact letters | Alignment (%) | Usable exact letter pairs | Pair usability (%) | Nonspace edits / reference characters | Text disagreement (%) |
| --- | --- | --- | ---: | --- | ---: | --- | ---: |
| random (12) | German pretrained | 116/194 | 59.79 | 70/172 | 40.70 | 79/196 | 40.31 |
| random (12) | READ-finetuned | 33/194 | 17.01 | 6/172 | 3.49 | 162/196 | 82.65 |
| random (12) | IAM-finetuned | 142/194 | 73.20 | 91/172 | 52.91 | 71/196 | 36.22 |
| German-letter examples (7) | German pretrained | 59/98 | 60.20 | 32/85 | 37.65 | 40/100 | 40.00 |
| German-letter examples (7) | READ-finetuned | 25/98 | 25.51 | 7/85 | 8.24 | 75/100 | 75.00 |
| German-letter examples (7) | IAM-finetuned | 69/98 | 70.41 | 42/85 | 49.41 | 34/100 | 34.00 |

Groups have different selection rules; do not pool them into a representative
corpus score. Nonspace disagreement is case-sensitive edit distance/reference
length after removing whitespace, not cleaned benchmark CER. None of the three
models matches any of the 19 complete supplied transcripts after whitespace
removal. Text alignment and component usability do not measure geometric box
accuracy or verified ink-connection labels.

Across all selected labels, special-letter matches are German 4/34 (ä 1/3,
ö 2/6, ü 1/6), READ 1/34 (ü 1/6), IAM 0/34. All checkpoints match 0/16 ß
occurrences. IAM has no ß class; READ lacks separate Ä and Ü classes. German
pretrained has no native alphabet gaps on this sample but still fails ß. Keep
all occurrences in the denominators. In the complete supplied training labels,
ß appears 3,999 times across 3,380 of 4,745 images; this is a label count, not a
verified visible-character count.

IAM remains strongest on the random sample, with substantial remaining errors.
Changing to DHSD does not establish a ready-to-use German evidence pipeline.
DHSD words/phrases, preprocessing and label mix differ from ScaDS lines, so
cross-pilot percentage differences cannot isolate corpus quality or transfer.
Different model alphabets and training histories also prevent a causal style
claim. No checkpoint, dataset or production evidence condition is adopted.

**Outputs and reproducibility.**
[outputs/dhsd_dtlr_checkpoint_check_20261121_v1/](../../../DTLR/outputs/dhsd_dtlr_checkpoint_check_20261121_v1/)
contains 35 local Git-ignored files: CSV/image inspection, fixed selection,
resolved run/checkpoint manifests, detections, 57 metric rows, 795 pair rows,
paired predictions, nine PNG/PDF figure pairs and an executed notebook snapshot.
The notebook embeds all nine figures and every selected case. Source image,
CSV, code and checkpoint hashes are stored in the manifests.

- DTLR revision: 4a74692e16d11c9744fa71cd01ee5a982f6aa67b (iam-handwriting-bpe-unigram).
- TVA revision: dfb95e375ffb5dc084ab45b6243bdfe3ef0bd604 (forced-alignment).
- Existing uncommitted DTLR ScaDS notebook/docs work and TVA's untracked
  TOKENIZER_COMPATIBILITY_AUDIT.md are preserved and recorded in the manifest.
- dataset_inspection.json SHA-256:
  e2734e62fd5c713879fa8b2b35cf33841c2e286fac33f471019773f97ff09283.
- selection.json SHA-256:
  4d5e14198ddb7d1ceb841c37884fd4f71afcfd27c9aca5ab7395388030cc5c5b.
- manifest.json SHA-256:
  ba736056ed9be8a231ab74fbdbfb3e9649633831478b6501a3f403dcb7b9789d.
- line_metrics.csv SHA-256:
  613a55077e539e9253df417bf425c9679d832755742fae9746c53b8dc6d53c81.
- group_summary.json SHA-256:
  1aa1c613a99fd6c5b0395a2fa8b1ce1947fc31728a578ed706cba3a24972c04d.
- pair_diagnostics.json SHA-256:
  21c41f65a07fb345d04f821617ba60465f8c0b1c6b5e3644562b7e203cba498f.
- completion.json SHA-256:
  727c7cd3bc41b8aa1b58a1fc5c431c7619af20e5d55b4d51316b17cd573a186d.
- Notebook source SHA-256:
  31b527476c330c596e0333e5ad11c27d5b6e777e01a3059ebbb83c65cd582b0b.

**Verification.** All six code cells pass in the real dtlr-poc kernel
(Python 3.11.0, torch 2.1.0+cu118, RTX 4060 Laptop GPU). An independent
rolling-row edit-distance implementation confirms all 57 metric rows. Native
class IDs, pair counts, summary denominators, selected image/CSV hashes and
all nine embedded/exported PNGs reconcile; nine PDFs exist. Source-only and
representative box/chart layouts were inspected. All 220 prior ScaDS notebook/
output files retain identical hashes. A targeted cache check reruns the unchanged
model, score, plot and completion cells with authenticated frozen inputs; it
reuses all three prediction caches and preserves all 35 output files. The slow
full-image audit is not repeated in that targeted check. The first execution
attempt hit a runner output timeout during the full image audit, before inference;
a rerun with progress monitoring completed. No training, dependency, model-library
change, threshold tuning, source-data edit, full test suite or construction
export was needed. Next: human reference/box review and a declared adaptation or
image-alignment plan before any full German evidence extraction.

## 2026-11-21 — A100 IAM-to-DHSD setup (software verification)

The user requested a notebook/setup ready to clone and train over SSH on one
A100. Added an isolated package under DTLR training/dhsd and
[DHSD_A100_Training.ipynb](../../../DTLR/DHSD_A100_Training.ipynb). The
[setup guide](../../../DTLR/training/dhsd/README.md) contains exact transfer,
Conda/CUDA build, tmux, preparation, preflight, benchmark, training, resume and
explicit final-evaluation commands. This is implementation validation, not a
completed German training experiment or A100 benchmark.

The launcher reuses DTLR's unmodified model and adapted CTC loss. It avoids the
upstream loop's silent exception skipping and image-count iteration limit.
Successful optimizer updates have an explicit budget. The pilot uses 1,000
classifier updates then 19,000 network updates, batch four, seed 42, AdamW,
head/network/backbone learning rates 1e-4/1e-5/1e-6, norm limit 0.01 and
validation/save every 1,000 updates. Float32 with TF32 is the default; custom
CUDA ops are not assumed AMP-safe. A100 extensions are built for architecture
8.0 with the existing pinned Python 3.11.0 / torch 2.1.0+cu118 / CUDA 11.8 runtime.

Writer-disjoint preparation replaces the publisher's overlapping split:
27/5/5 writers and 4,354/805/780 images. Test writer IDs are 24,30,31,6,8;
none appeared in the earlier 18-writer preview. Source CSV/image checksums,
raw supplied labels and split definitions are frozen. No independent human
label verification is claimed. Test labels/frequencies are not used for model
alphabet construction: preserve all native IAM IDs and append declared German
characters plus unsupported characters observed in training. For this release
this appends ß and š, making 168 classes. New rows use seeded existing-row
initialization; all original rows/IDs and decoder sharing are preserved.

Native IAM is evaluated once on the same validation images. Checkpoint
selection uses minimum raw validation CER; ties keep the earlier step and WER
comes from the same checkpoint. Detection scoring remains score >0.3, NMS 0.5,
top-k 900. The test set is never evaluated automatically. The companion
notebook shows commands and reviews logs/validation boxes without auto-launching
training. Lower text error does not validate box geometry or ink connectivity.

Local verification used the RTX 4060 dtlr-poc environment. Thirteen focused tests
pass. A four-update, batch-one, reduced-resolution smoke job covers two head
and two network updates. Another job used batch two and two workers, stopped
at step 2 and resumed to step 4. Its step-2 checkpoint stays byte-identical;
model/optimizer/RNG resume, stage changes, finite parameters and strict 168-class
checkpoint loading pass. A separate validation invocation reproduces the saved
selected-checkpoint error counts/CER/WER. These four-image smoke scores are
software checks, not a German recognition result. An initial preflight stopped
before updates on unsupported training š; the corrected extension policy is
covered by a test. All five notebook cells execute and both rendered figures
were inspected. Shell syntax checks pass. Data preparation reproduces byte for
byte in a clean clone. No upstream source, prior image result, OnHW artifact,
source dataset or original checkpoint was changed. A100-specific compilation,
production batch memory, throughput, convergence and full training remain pending.
A final CUDA stop/resume job also recovered deliberately missing latest pointers
and stale best metadata from complete step files, then reproduced the saved
validation metrics. Session-specific validation files protect replayed attempts.

Code-only local branch: codex/dhsd-a100-training; commit 87651f819daa15b20801d871cd1eef09d1060718, based on 4a74692e16d11c9744fa71cd01ee5a982f6aa67b through two setup commits. The cumulative change contains only the 15 new training/notebook files. A temporary Git index preserved the active branch and unrelated work; no GitHub/GitLab push occurred.

Private transfer artifact:
[dtlr-dhsd-a100-kit.tar](../../../DTLR/outputs/dhsd_a100_setup_20261121_v2/dtlr-dhsd-a100-kit.tar),
650,670,080 bytes. It includes a full-history Git bundle, original DHSD ZIP,
original IAM checkpoint1799.pth, prepared manifests, START_HERE.sh and checksums.
It contains no compiled RTX binaries or local smoke checkpoints. The starter
was tested in a clean deployment directory: payload authentication, clone,
data extraction and weight paths pass; all thirteen tests also pass from that
clone. Original weights/data are included for private transfer, not publication.

- Transfer archive SHA-256:
  21cc6d3814488207105b8c23c726f509d50b6ef5b16d207d6d566dcf8317d323.
- Initial IAM checkpoint SHA-256:
  d076f1276d973c2e3a945238738174b4ce9ebc87257633832bf32be00e473b8f.
- Prepared train/validation/test JSON SHA-256:
  9b37c4a0eb558af162852a7ab0ee26a93d666d4ffa94464591c9e99d60d7be16;
  434ef04f28d15b893f9ffe410c0b978615387484ba8d636a307e2d46101bfadc;
  bde689a5bd1767dd9433ed70bc6e5be2ed1c3ff94ebbeb2a62b27cb1dde1c2a9.
- Further code/asset hashes and bundle identity are in
  [KIT_MANIFEST.json](../../../DTLR/outputs/dhsd_a100_setup_20261121_v2/kit/KIT_MANIFEST.json).
- [Verification limits](../../../DTLR/training/dhsd/VERIFICATION.md) distinguish
  local software checks from unrun A100/full-training work.

Next: copy the private kit to the allocated A100, build the pinned runtime and
native extensions, run the four-update preflight and 200-update production-size
benchmark, inspect memory/speed, then launch the bounded pilot. The earlier
6–12 GPU-hour estimate is not a measured A100 runtime. No adaptation gain is
claimed by preparing this setup.

## 2026-12-02 — DHSD manual-join annotation batches and pilot bigram tokenizer

Committed three manually labeled DHSD training-split join workbooks and a
Batch-1 pilot DP bigram tokenizer on the dedicated `dhsd-image-evidence`
branch (commit `39fbbc5`, branched from `handwriting-tokenizers-v1` at
`ae20c4c`). All samples come from the frozen writer-disjoint DHSD v1.0.0
training split (`9b37c4a0eb558af162852a7ab0ee26a93d666d4ffa94464591c9e99d60d7be16`).

### Annotated workbook summary

| Batch | File | Images | Writers | Labeled rows | Connected | Disconnected | Unclear | Blank |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 (`DHSD-manual-joins-v1`) | [DHSD_manual_joins.xlsx](../../outputs/dhsd-manual-joins-20261128/DHSD_manual_joins.xlsx) | 24 | 8 | 316 | 94 | 220 | 2 | 0 |
| 2 (`DHSD-manual-joins-v2`) | [DHSD_manual_joins_batch_2.xlsx](../../outputs/dhsd-manual-joins-20261128/DHSD_manual_joins_batch_2.xlsx) | 32 | 8 new | 444 | 140 | 304 | 0 | 0 |
| 3 (`DHSD-manual-joins-v3`) | [DHSD_manual_joins_batch_3.xlsx](../../outputs/dhsd-manual-joins-20261128/DHSD_manual_joins_batch_3.xlsx) | 144 | 27 | 2,021 | 478 | 1,527 | 16 | 0 |
| **Total** | | **200** | | **2,781** | **712** | **2,051** | **18** | **0** |

Batch 1 originally expected 318 boundaries and was corrected to 316 after
recording one transcription correction (`Plänterwald` -> `Pläntwald` on
`german_hw_data/writer33/33_160.png`).

### Batch-1 pilot tokenizer (`tokenizer-v0`)

Built from Batch 1 only (`trainer_revision`: `ae20c4c82aecfb4b779a193fe81537101c159b03`),
using `minimum_clear=5`, `minimum_writers=3`, `minimum_rate=0.5`, and
`encoding_policy="dp"`.

- Output vocabulary: 72 classes (66 character tokens + 6 selected bigrams).
- Selected bigrams (connected / clear, clear writers, connected rate):
  `er` (13/15, 7 writers, 0.8667), `tr` (9/12, 6 writers, 0.7500),
  `en` (6/9, 5 writers, 0.6667), `ch` (3/5, 5 writers, 0.6000),
  `he` (3/5, 5 writers, 0.6000), `ro` (3/5, 3 writers, 0.6000).
- Round-trip check: 4,354 / 4,354 frozen DHSD training transcriptions passed.

### Reproducibility identifiers and caveats

- [DHSD_manual_joins.xlsx](../../outputs/dhsd-manual-joins-20261128/DHSD_manual_joins.xlsx):
  SHA-256 `ba5976c75cad4359cc85d3b6fc2cc72495c3a663e9de5246ef081449161365cf`.
- [DHSD_manual_joins_batch_2.xlsx](../../outputs/dhsd-manual-joins-20261128/DHSD_manual_joins_batch_2.xlsx):
  SHA-256 `84a6334f34225d25900e08f9386de96cd08186065389871aa36678229c6715d5`.
- [DHSD_manual_joins_batch_3.xlsx](../../outputs/dhsd-manual-joins-20261128/DHSD_manual_joins_batch_3.xlsx):
  SHA-256 `4f620d2df6f7d5c3fce47bc34fb39dd921cfd10151f36fc28d4953a5619af62e`.
- [dhsd_manual_bigram_v0.json](../../outputs/dhsd-manual-joins-20261128/tokenizer-v0/dhsd_manual_bigram_v0.json):
  SHA-256 `85670e0f2f4f231cb770601e2d091f5840235c490bad1d0fb6d0b2567e6124f4`.
- [dhsd_manual_bigram_v0.scores.json](../../outputs/dhsd-manual-joins-20261128/tokenizer-v0/dhsd_manual_bigram_v0.scores.json):
  SHA-256 `75c59ec47d8706ae74adce63b3453e575716a9b2711aa069aa25e0743d3310ac`.
- [manual_join_evidence.json](../../outputs/dhsd-manual-joins-20261128/tokenizer-v0/manual_join_evidence.json):
  SHA-256 `5259ec6805d6d4d1df12788b2689e05c18ba94f00e1a82d1b86293b1d35b87d7`.

Batches 2 and 3 have not yet been aggregated into an updated evidence table
or tokenizer. No OnHW recognition model has been trained or evaluated with
these manual-join artifacts.

## 2026-12-02 — DHSD manual-join Batches 1–3 evidence and matched OnHW fold-0 Bigram pilot prepared

Aggregated all three committed DHSD manual-join workbooks (`39fbbc5`) into a
reusable connectivity evidence artifact and froze a matched 75-class OnHW-Words500
fold-0 Bigram pilot (handwriting vs. DHSD-linguistic, zero OnHW label use during
construction). No GPU recognition training was executed in this step.

### Evidence aggregation and integrity audit

- Artifact: [artifacts/evidence/dhsd/dhsd_manual_joins_v1.json](../../artifacts/evidence/dhsd/dhsd_manual_joins_v1.json)
  (SHA-256 `51c0aad69c8fb0799beddad18f19b4fc693d6d6c0e596fc6f6f42894ef7fea59`).
- Coverage: 200 unique training images, 27 unique writers (7–8 images each),
  2,781 labeled boundaries (712 Connected, 2,051 Disconnected, 18 Unclear, 0 blank),
  408 unique case-sensitive pairs (406 in the 59-char OnHW alphabet; 250 observed
  in OnHW WI fold-0 training labels, covering 84.2% of OnHW boundary occurrences).
- Overall clear connectivity is 25.77% (712 / 2,763), with strong writer style
  variance (4/27 writers >50%, 17/27 <25%, range 0.0%–78.6%).
- Integrity checks: 0 overlapping images across batches, 0 duplicate
  `(image, left_pos)` rows, 0 non-training images and 0 writer mismatches against
  the frozen DHSD train split (`9b37c4a0eb558af162852a7ab0ee26a93d666d4ffa94464591c9e99d60d7be16`),
  0 pair-sequence vs. transcription discrepancies across all 200 images, and
  154/154 exact pair reproduction of Batch 1's `manual_join_evidence.json`.

### Frozen 75-class tokenizers (blank + 59 OnHW chars + 15 bigrams)

Both tokenizers use the 3,792 unique transcriptions from the frozen DHSD
training split (`4,354` rows) and the fixed 59-character OnHW alphabet (`""` at
ID 0, Unicode-sorted single characters at IDs 1–59, bigrams at IDs 60–74 ordered
by DHSD unique-text frequency with alphabetical tie-breaking per D024):

- **Handwriting Bigram** (`artifacts/tokenizers/onhw/handwriting/dhsd_manual_bigram_v1/`):
  all 15 OnHW-alphabet pairs passing `clear >= 10`, `clear_writers >= 5`, and
  `writer_balanced_connected_rate >= 0.30` (the exact same 15 pairs pass under
  raw rate `>= 0.30`):
  `aß, tr, er, en, ch, le, el, au, ei, ck, us, ha, tt, al, ld`.
  `0.scores.json` stores writer-balanced connected rates.
- **Matched Linguistic Bigram** (`artifacts/tokenizers/onhw/linguistic/dhsd_bigram_v1/`):
  top 15 letters-only OnHW-alphabet bigrams by DHSD unique-text frequency:
  `ße, ra, aß, tr, er, St, st, en, ch, te, tz, he, ne, de, le`.
  `0.scores.json` stores DHSD unique-text counts.
- **Overlap:** 6 of 15 pairs (`aß, tr, er, en, ch, le`).

### Round-trip and OnHW compression verification

Both tokenizers passed exhaustive encode/decode round-trip verification with
**0 failures and 0 blank tokens** across all 25,199 OnHW WI fold-0 labels and
all 25,199 OnHW WD fold-0 labels under both greedy and DP segmentation:

| Tokenizer | Split | Samples | Greedy chars/tok (used) | DP chars/tok (used) | Round-trip fails / blanks |
| --- | --- | ---: | --- | --- | ---: |
| Handwriting (75) | OnHW WI f0 train | 19,907 | 1.1687 (14/15) | 1.1687 (14/15) | 0 / 0 |
| Handwriting (75) | OnHW WI f0 val | 5,292 | 1.1685 (14/15) | 1.1685 (14/15) | 0 / 0 |
| Handwriting (75) | OnHW WD f0 train | 20,163 | 1.1749 (14/15) | 1.1749 (14/15) | 0 / 0 |
| Handwriting (75) | OnHW WD f0 val | 5,036 | 1.1455 (11/15) | 1.1455 (11/15) | 0 / 0 |
| Linguistic (75) | OnHW WI f0 train | 19,907 | 1.1559 (15/15) | 1.1559 (15/15) | 0 / 0 |
| Linguistic (75) | OnHW WI f0 val | 5,292 | 1.1558 (15/15) | 1.1558 (15/15) | 0 / 0 |
| Linguistic (75) | OnHW WD f0 train | 20,163 | 1.1579 (15/15) | 1.1579 (15/15) | 0 / 0 |
| Linguistic (75) | OnHW WD f0 val | 5,036 | 1.1482 (13/15) | 1.1482 (13/15) | 0 / 0 |

(`ld` is preempted by earlier greedy/DP pairs such as `el` or `al` on OnHW
words, so 14/15 handwriting bigrams emit in fold-0 training.)

### Configs and reproducibility identifiers

- Configs: [configs/thesis/onhw/dhsd_manual_pilot/](../../configs/thesis/onhw/dhsd_manual_pilot/)
  (`bigram_handwriting_{wd,wi}.yaml`, `bigram_linguistic_{wd,wi}.yaml`,
  matching B0: `BLConv-B + BiLSTM-B + CTC`, `size_batch: 64`, 300 epochs,
  seed 42, greedy `tokenizer: bigram`).
- [dhsd_manual_joins_v1.json](../../artifacts/evidence/dhsd/dhsd_manual_joins_v1.json):
  SHA-256 `51c0aad69c8fb0799beddad18f19b4fc693d6d6c0e596fc6f6f42894ef7fea59`.
- [handwriting/dhsd_manual_bigram_v1/0.json](../../artifacts/tokenizers/onhw/handwriting/dhsd_manual_bigram_v1/0.json):
  SHA-256 `013224d0e590110ddf0fc2c632e560eacbff16502d3e8db877165ba3d0eac597`.
- [handwriting/dhsd_manual_bigram_v1/0.scores.json](../../artifacts/tokenizers/onhw/handwriting/dhsd_manual_bigram_v1/0.scores.json):
  SHA-256 `719d2243713dc088c9eeb972d7b588dbb9e12414dd564b9fbdc0f972f28732f8`.
- [linguistic/dhsd_bigram_v1/0.json](../../artifacts/tokenizers/onhw/linguistic/dhsd_bigram_v1/0.json):
  SHA-256 `da1645b3e76edc8e0d15934f5f79c06cd5f4edb32998136da2781a9bdf7775a7`.
- [linguistic/dhsd_bigram_v1/0.scores.json](../../artifacts/tokenizers/onhw/linguistic/dhsd_bigram_v1/0.scores.json):
  SHA-256 `1db3a5321dbfe922f2cc4fac5f23f905324cdf02ba07706e6d80a261e5fbf036`.

Next: run the four fold-0 OnHW recognition trainings on GPU from the
`dhsd-image-evidence` worktree. This is a fold-0 development pilot with 15
bigrams; five-fold evaluation and larger vocabularies remain separate steps.

## 2026-12-03 — OnHW fold-0 DHSD manual-join 75-class Bigram pilot results

Ran the four B0-matched OnHW-Words500 right-handed fold-0 pilot conditions
(`BLConv-B + BiLSTM-B + CTC`, raw 13-channel IMU, seed 42, batch size 64,
300 epochs, greedy `tokenizer: bigram`, 75 output classes) on branch
`dhsd-image-evidence` (started from commit `4fdcad2`; `handwriting_bigram_v1_wd`
resumed on 2026-12-05 from commit `1906a0f` with unchanged model/training code
and the same frozen tokenizer).

All four runs completed all 300 epochs (`0..299`, zero missing epochs).
Both WD runs hit a Matplotlib `TkAgg` / DataLoader worker fork abort during
initial execution and resumed cleanly with `MPLBACKEND=Agg` from `latest.pth`
(`linguistic_bigram_v1_wd` resumed at epoch 122 on 2026-12-03;
`handwriting_bigram_v1_wd` resumed at epoch 176 on 2026-12-05, with zero metric
mismatches across pre-resume epochs `0..175` and identical resolved YAML except
`checkpoint`).

**Metric rule:** CER and WER are reported from the **same epoch**, selected by
lowest validation CER (earliest epoch on a tie). Independently selected best
WER is listed in a separate column for traceability.

### Fold-0 validation results (300-epoch completed runs)

| Split | Condition | Classes | CER (%) | WER at best-CER epoch (%) | Best-CER epoch | Independent best WER (%) (epoch) | Final epoch-299 CER / WER (%) |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| WI/RH f0 | B0 Character reference (`cv_workstation/0`) | 60 | 15.6041 | 28.2880 | 244 | 27.9478 (269) | — |
| WI/RH f0 | DHSD Linguistic Bigram (`dhsd_bigram_v1`) | 75 | [16.3002](../../results/thesis/onhw/dhsd_manual_pilot/linguistic_bigram_v1_wi/0/train_20261203190741.json) | 27.5132 | 272 | 27.4376 (274) | 16.5391 / 27.7400 |
| WI/RH f0 | DHSD Handwriting Bigram (`dhsd_manual_bigram_v1`) | 75 | [15.9885](../../results/thesis/onhw/dhsd_manual_pilot/handwriting_bigram_v1_wi/0/train_20261203172736.json) | 27.0975 | 284 | 27.0975 (284) | 16.0197 / 27.1731 |
| WD/RH f0 | B0 Character reference (`cv_workstation/0`) | 60 | 12.4899 | 35.5639 | 259 | 35.4051 (271) | — |
| WD/RH f0 | DHSD Linguistic Bigram (`dhsd_bigram_v1`, resumed ep 122) | 75 | [15.6308](../../results/thesis/onhw/dhsd_manual_pilot/linguistic_bigram_v1_wd/0/train_20261203224056.json) | 40.8062 | 286 | 40.5083 (252) | 15.6694 / 40.8856 |
| WD/RH f0 | DHSD Handwriting Bigram (`dhsd_manual_bigram_v1`, resumed ep 176) | 75 | [15.1015](../../results/thesis/onhw/dhsd_manual_pilot/handwriting_bigram_v1_wd/0/train_20261205205113.json) | 38.8205 | 285 | 38.8006 (278) | 15.1190 / 38.8006 |

### Initial fold-0 observations and caveats

- **WI/RH fold 0 (5,292 validation recordings, 11 unseen writers, avg ref length 5.456727):**
  Handwriting Bigram improves over matched DHSD Linguistic Bigram by
  **−0.3117 CER points** (`15.9885%` vs. `16.3002%`) and **−0.4157 WER points**
  (`27.0975%` vs. `27.5132%`) at the best-CER checkpoint (and −0.3401 points on
  independent best WER). Relative to the 60-class B0 character reference, both
  75-class Bigram models slightly increase CER (+0.3844 points for handwriting,
  +0.6961 points for linguistic) while reducing WER (−1.1905 points for
  handwriting, −0.7748 points for linguistic at best-CER epoch).
- **WD/RH fold 0 (5,036 validation recordings, 53 writers, avg ref length 5.664615):**
  Handwriting Bigram improves over matched DHSD Linguistic Bigram by
  **−0.5293 CER points** (`15.1015%` vs. `15.6308%`) and **−1.9857 WER points**
  (`38.8205%` vs. `40.8062%`) at the best-CER checkpoint (and **−1.7077 points**
  on independent best WER, `38.8006%` at epoch 278—tied at epochs 278, 293,
  294, 298, and 299—vs. `40.5083%` at epoch 252). Relative to the 60-class B0
  character reference (`12.4899%` CER / `35.5639%` WER), both 75-class Bigram
  models remain behind on WD (+2.6116 CER and +3.2566 WER for handwriting;
  +3.1409 CER and +5.2423 WER for linguistic).
- **Summary across both fold-0 splits:** `dhsd_manual_bigram_v1` beats the
  matched external DHSD linguistic partner (`dhsd_bigram_v1`) on both CER and
  WER in both WI and WD. In-domain OnHW-frequency 75-class linguistic controls
  (`onhw_wi_bigram_v1`, `onhw_wd_bigram_v1`, commit `1906a0f`) remain to be run
  to test whether this gain holds against an OnHW-frequency baseline.
- Single-fold, single-seed development pilot only; no statistical significance
  or five-fold conclusion is claimed from fold 0 alone.

### Reproducibility identifiers (completed 300-epoch runs)

**Handwriting Bigram WI (`handwriting_bigram_v1_wi`, 300/300 epochs):**

- Code commit: `4fdcad2` (`dhsd-image-evidence`).
- [train_20261203172736.json](../../results/thesis/onhw/dhsd_manual_pilot/handwriting_bigram_v1_wi/0/train_20261203172736.json):
  SHA-256 `35f77b84547254dd51c4c3a5f3cfb2b5881cd242fad99add1ae8648e41d8734c`.
- [train_20261203172736.yaml](../../results/thesis/onhw/dhsd_manual_pilot/handwriting_bigram_v1_wi/0/train_20261203172736.yaml):
  SHA-256 `ef245d4da89357af00003479996db03c39890ea0df19de1798164e0ccca889ac`.
- `checkpoints/best_cer.pth` (and `best_wer.pth`, epoch 284):
  SHA-256 `1a7519aa1fb4f78f1dd7aea9d6046966694a553e6d921c85d00c396a43b415f2`.

**Linguistic Bigram WI (`linguistic_bigram_v1_wi`, 300/300 epochs):**

- Code commit: `4fdcad2` (`dhsd-image-evidence`).
- [train_20261203190741.json](../../results/thesis/onhw/dhsd_manual_pilot/linguistic_bigram_v1_wi/0/train_20261203190741.json):
  SHA-256 `ff1436539cb5daa908dbdca8b8c71b72db1435c5b7978c39d40b181d758e10ff`.
- [train_20261203190741.yaml](../../results/thesis/onhw/dhsd_manual_pilot/linguistic_bigram_v1_wi/0/train_20261203190741.yaml):
  SHA-256 `6680258bed96134668a5315c2051084304865b354bbdbc6bc2edeea32076031e`.
- `checkpoints/best_cer.pth` (epoch 272):
  SHA-256 `199ad1a97d64a20316fe816a493fa92217f5439b456a6444a9d03a2d499616f9`.
- `checkpoints/best_wer.pth` (epoch 274):
  SHA-256 `6b9cae874c69c818649c8c7b43e9291a6ec3ce037b6ebd55df11ecefca28471b`.

**Linguistic Bigram WD (`linguistic_bigram_v1_wd`, 300/300 epochs; resumed at epoch 122):**

- Code commit: `4fdcad2` (`dhsd-image-evidence`).
- Pre-resume segment (`0..121`): `train_20261203215335.json`
  (SHA-256 `16361db0f5a81d761fc3109160c9f0ccae8a4586117fc9e4003cc5e97b14f324`).
- Full 300-epoch metrics [train_20261203224056.json](../../results/thesis/onhw/dhsd_manual_pilot/linguistic_bigram_v1_wd/0/train_20261203224056.json):
  SHA-256 `b3f2e51f383fe360026475ce2275f0db445952cd4beade8e103205660bcb695c`.
- Resolved resume config [train_20261203224056.yaml](../../results/thesis/onhw/dhsd_manual_pilot/linguistic_bigram_v1_wd/0/train_20261203224056.yaml):
  SHA-256 `f5acc136a7d1c2478439bb9e3cc95115336fda7fa46b8a770a6a88179430fc3a`.
- `checkpoints/best_cer.pth` (epoch 286):
  SHA-256 `b124b9c8e8c3f60c2b653149f21b63488d2dc468d59217cc35a14bf16bee4c0d`.
- `checkpoints/best_wer.pth` (epoch 252):
  SHA-256 `f7d55951e167481868c4911f17b0fd2eb5dae49d55607c014c55b4d27e5bf5b8`.

**Handwriting Bigram WD (`handwriting_bigram_v1_wd`, 300/300 epochs; resumed at epoch 176 on 2026-12-05):**

- Code commits: `4fdcad2` (epochs `0..175`), `1906a0f` (resume epochs `176..299`, `dhsd-image-evidence`, training/model code unchanged).
- Pre-resume segment (`0..175`): `train_20261203205035.json`
  (SHA-256 `a1cd90e5e7861ae2274d318931171f4f4c083280afedea4626ccd1a8c643514b`).
- Full 300-epoch metrics [train_20261205205113.json](../../results/thesis/onhw/dhsd_manual_pilot/handwriting_bigram_v1_wd/0/train_20261205205113.json):
  SHA-256 `b0c2c527ea4b61692ff4a707c7abb2bf7ea7351a049d4d7732e2a03f90bf0481`.
- Resolved resume config [train_20261205205113.yaml](../../results/thesis/onhw/dhsd_manual_pilot/handwriting_bigram_v1_wd/0/train_20261205205113.yaml):
  SHA-256 `b912daacf0b9e9e6e9a711a0e7f3029ed2a38da13e8e1c4d331615cb51ce6b42`.
- Resume log [train_20261205205113.log](../../results/thesis/onhw/dhsd_manual_pilot/handwriting_bigram_v1_wd/0/train_20261205205113.log):
  SHA-256 `ce12fe5496822fa1bc2c5974852863da23bd25d8b1092bf09d4d5f8ca5c67940`.
- Predictions `train_preds_20261205205113.json`:
  SHA-256 `4cacc0a5b8f25da7ad5a6439dbbf14ec0e1b46b6b30a3c74f3c4bf99ec535d9b`.
- `checkpoints/best_cer.pth` (epoch 285):
  SHA-256 `8972a5f73f6915e8dab94772a4420877ae73e972ac9513cb3a61d78f8cea1b23`.
- `checkpoints/best_wer.pth` (epoch 278):
  SHA-256 `0b29f3161839e241650566f55d3390942c5cf3c3ee5fd282f44e551fd639bbd1`.

## 2026-12-06 — OnHW fold-0 in-domain 75-class linguistic Bigram controls (6-way comparison)

Ran the two B0-matched 75-class in-domain OnHW-frequency linguistic controls
(`bigram_onhw_linguistic_wi.yaml` and `bigram_onhw_linguistic_wd.yaml`,
commit `1906a0f` on branch `dhsd-image-evidence`, `BLConv-B + BiLSTM-B + CTC`,
raw 13-channel IMU, seed 42, batch size 64, 300 epochs, greedy
`tokenizer: bigram`, `PYTHONHASHSEED=42`, `MPLBACKEND=Agg`). Both runs
completed all 300 epochs (`0..299`, zero missing epochs) without interruption.

### In-domain 75-class control tokenizers (built from fold-0 train labels only)

Each control selects the top 15 letters-only OnHW-alphabet bigrams by
unique-word frequency in its own fold-0 training split (zero validation labels
used; blank at ID 0, 59 Unicode-sorted OnHW characters at IDs 1–59, bigrams at
IDs 60–74 ordered by unique-train-word frequency with alphabetical
tie-breaking; 0 round-trip failures and 0 blank tokens across all 25,199
labels in each split):

- **OnHW WI Linguistic (`onhw_wi_bigram_v1`, 501 unique WI fold-0 train words):**
  `en, er, ei, ch, te, in, ie, de, ge, ne, be, st, he, se, nd` (15/15 used,
  greedy compression `1.2202` chars/token on WI fold-0 train; overlap with
  `dhsd_manual_bigram_v1`: 4/15 — `en, er, ei, ch`).
- **OnHW WD Linguistic (`onhw_wd_bigram_v1`, 479 unique WD fold-0 train words):**
  `en, er, ei, ch, te, in, ie, de, ge, ne, be, st, he, se, it` (15/15 used,
  greedy compression `1.2222` chars/token on WD fold-0 train; overlap with
  `dhsd_manual_bigram_v1`: 4/15 — `en, er, ei, ch`).

### Complete 6-way OnHW fold-0 comparison (300-epoch completed runs)

**Metric rule:** CER and WER are reported from the **same epoch**, selected by
lowest validation CER (earliest epoch on a tie). Independently selected best
WER is listed in a separate column for traceability.

| Split | Condition | Classes | Train chars/tok | CER (%) | WER at best-CER epoch (%) | Best-CER epoch | Independent best WER (%) (epoch) | Final epoch-299 CER / WER (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| WI/RH f0 | B0 Character reference (`cv_workstation/0`) | 60 | 1.0000 | 15.6041 | 28.2880 | 244 | 27.9478 (269) | — |
| WI/RH f0 | External DHSD Linguistic (`dhsd_bigram_v1`) | 75 | 1.1559 | [16.3002](../../results/thesis/onhw/dhsd_manual_pilot/linguistic_bigram_v1_wi/0/train_20261203190741.json) | 27.5132 | 272 | 27.4376 (274) | 16.5391 / 27.7400 |
| WI/RH f0 | In-domain OnHW Linguistic (`onhw_wi_bigram_v1`) | 75 | 1.2202 | [16.3625](../../results/thesis/onhw/dhsd_manual_pilot/onhw_linguistic_bigram_v1_wi/0/train_20261205215420.json) | 26.9652 | 284 | 26.9652 (284) | 16.5495 / 27.1731 |
| WI/RH f0 | **DHSD Handwriting (`dhsd_manual_bigram_v1`)** | 75 | 1.1687 | [15.9885](../../results/thesis/onhw/dhsd_manual_pilot/handwriting_bigram_v1_wi/0/train_20261203172736.json) | 27.0975 | 284 | 27.0975 (284) | 16.0197 / 27.1731 |
| WD/RH f0 | B0 Character reference (`cv_workstation/0`) | 60 | 1.0000 | 12.4899 | 35.5639 | 259 | 35.4051 (271) | — |
| WD/RH f0 | External DHSD Linguistic (`dhsd_bigram_v1`, resumed ep 122) | 75 | 1.1579 | [15.6308](../../results/thesis/onhw/dhsd_manual_pilot/linguistic_bigram_v1_wd/0/train_20261203224056.json) | 40.8062 | 286 | 40.5083 (252) | 15.6694 / 40.8856 |
| WD/RH f0 | In-domain OnHW Linguistic (`onhw_wd_bigram_v1`) | 75 | 1.2222 | [16.1426](../../results/thesis/onhw/dhsd_manual_pilot/onhw_linguistic_bigram_v1_wd/0/train_20261205234115.json) | 39.6346 | 261 | 39.0786 (283) | 16.2933 / 39.2176 |
| WD/RH f0 | **DHSD Handwriting (`dhsd_manual_bigram_v1`, resumed ep 176)** | 75 | 1.1749 | [15.1015](../../results/thesis/onhw/dhsd_manual_pilot/handwriting_bigram_v1_wd/0/train_20261205205113.json) | 38.8205 | 285 | 38.8006 (278) | 15.1190 / 38.8006 |

### Observations and caveats

- **WD/RH fold 0 (unseen words — primary generalization check):**
  `dhsd_manual_bigram_v1` outperforms **both** 75-class linguistic baselines on
  **both** CER and WER:
  - vs. in-domain OnHW Linguistic (`onhw_wd_bigram_v1`): **−1.0411 CER points**
    (`15.1015%` vs. `16.1426%`) and **−0.8141 WER points** (`38.8205%` vs.
    `39.6346%`) at best-CER checkpoint (**−0.2780 points** on independent best
    WER, `38.8006%` vs. `39.0786%`).
  - vs. external DHSD Linguistic (`dhsd_bigram_v1`): **−0.5293 CER points** and
    **−1.9857 WER points** at best-CER checkpoint (**−1.7077 points** on
    independent best WER).
  - Relative to 60-class B0 Character (`12.4899%` CER / `35.5639%` WER), all
    three 75-class Bigram conditions remain behind on WD (+2.6116 CER /
    +3.2566 WER for handwriting; +3.6527 CER / +4.0707 WER for OnHW linguistic).
- **WI/RH fold 0 (unseen writers, repeated 500-word vocabulary):**
  `dhsd_manual_bigram_v1` achieves the **lowest CER among all 75-class Bigram
  conditions**, beating in-domain OnHW Linguistic by **−0.3740 CER points**
  (`15.9885%` vs. `16.3625%`) and external DHSD Linguistic by **−0.3117 CER
  points** (`15.9885%` vs. `16.3002%`). On WER, in-domain OnHW Linguistic is
  slightly lower by **−0.1323 WER points** (`26.9652%` vs. `27.0975%`; both
  improve over B0 Character's `28.2880%` WER by −1.3228 and −1.1905 points).
- **Compression note:** the in-domain OnHW controls compress OnHW training text
  more strongly (`1.2202` WI / `1.2222` WD chars/token) than handwriting
  (`1.1687` / `1.1749`), which can contribute to their higher CER on unseen WD
  words. However, handwriting compresses slightly *more* than external DHSD
  Linguistic (`1.1687` vs. `1.1559` WI; `1.1749` vs. `1.1579` WD) and still
  beats DHSD Linguistic on both CER and WER in both splits, so lower
  compression alone does not explain the handwriting advantage.
- Single-fold, single-seed development pilot only; multi-fold evaluation is
  required before making statistical claims.

### Reproducibility identifiers (new in-domain control runs)

**In-domain OnHW Linguistic Bigram WI (`onhw_linguistic_bigram_v1_wi`, 300/300 epochs):**

- Code commit: `1906a0f` (`dhsd-image-evidence`).
- Tokenizer [onhw_wi_bigram_v1/0.json](../../artifacts/tokenizers/onhw/linguistic/onhw_wi_bigram_v1/0.json):
  SHA-256 `7cfcef096330fe2f8ea40ee427c30ebf6da23248e8a45f334dac56db975cc421`;
  `0.scores.json`: SHA-256 `ba2499e9c91c84c29da79011f62aa372433c2f1d54376961c274b532c26c440d`.
- Metrics [train_20261205215420.json](../../results/thesis/onhw/dhsd_manual_pilot/onhw_linguistic_bigram_v1_wi/0/train_20261205215420.json):
  SHA-256 `9a15c121515e94f5d55a0a143e5084d8df8e03407c478c0a554eff0539a942cd`.
- Resolved config [train_20261205215420.yaml](../../results/thesis/onhw/dhsd_manual_pilot/onhw_linguistic_bigram_v1_wi/0/train_20261205215420.yaml):
  SHA-256 `e9cffae673a2ac8ed80437add17eb6be6373755c0f84a6492e5c1ef1a1dd7a73`.
- Log [train_20261205215420.log](../../results/thesis/onhw/dhsd_manual_pilot/onhw_linguistic_bigram_v1_wi/0/train_20261205215420.log):
  SHA-256 `193fb8a30c03991c98e47e9402ee16cb3f1af31e8f8dcb71c8bc471164c4c43a`.
- Predictions `train_preds_20261205215420.json`:
  SHA-256 `cc2d713fbf3f9bd459e5554e0da9098b24d6f2a62349d6f7609715e577e57c4f`.
- `checkpoints/best_cer.pth` (and `best_wer.pth`, epoch 284):
  SHA-256 `5cb9f34c16226b5dd719930f2c472035ebbc192056a01408add03d8a34ccf59d`.

**In-domain OnHW Linguistic Bigram WD (`onhw_linguistic_bigram_v1_wd`, 300/300 epochs):**

- Code commit: `1906a0f` (`dhsd-image-evidence`).
- Tokenizer [onhw_wd_bigram_v1/0.json](../../artifacts/tokenizers/onhw/linguistic/onhw_wd_bigram_v1/0.json):
  SHA-256 `5ffcd130bbb14a99a8d157100442ad658c0cd1a14826463342746fbb852bf17f`;
  `0.scores.json`: SHA-256 `67ce56ba128ab58bed301e3551fe962132f92d9064ceedf00e7ef4bfa5050830`.
- Metrics [train_20261205234115.json](../../results/thesis/onhw/dhsd_manual_pilot/onhw_linguistic_bigram_v1_wd/0/train_20261205234115.json):
  SHA-256 `4693bd233f39258068ed9d47f53055785a8fb796d28ada75b0fccf4c6590349d`.
- Resolved config [train_20261205234115.yaml](../../results/thesis/onhw/dhsd_manual_pilot/onhw_linguistic_bigram_v1_wd/0/train_20261205234115.yaml):
  SHA-256 `f77e9467beaa73f711eb4fc3337b2df0613365fe581e77aa39b7b72a45f3f2ac`.
- Log [train_20261205234115.log](../../results/thesis/onhw/dhsd_manual_pilot/onhw_linguistic_bigram_v1_wd/0/train_20261205234115.log):
  SHA-256 `6fde9a74f4ef28311f38ef0bd3316b1cbb9c02b45ac850aa12cc0ce638efcc94`.
- Predictions `train_preds_20261205234115.json`:
  SHA-256 `f92930f4391e1687bfa68772c853e8cbcc9b03824ba7d6a2ef3ebe5ad9aef68b`.
- `checkpoints/best_cer.pth` (epoch 261):
  SHA-256 `66494828e3681b3cefb8ee5ef66f5c7257aa5c2c97772b3cd3037ce0e9bdfa41`.
- `checkpoints/best_wer.pth` (epoch 283):
  SHA-256 `4358d23146a73267920379da2028861c19ed1b1432789b21bd62d632c7b0247a`.


## 2026-10-11 — OnHW WI/RH character baseline: all five folds completed

Verified the user's completed fresh workstation run under
`results/thesis/baselines/B0_char_wi_rh_cv_workstation/`. These are the
OnHW-Words500 right-handed writer-independent character baselines, separate
from the ED experiments. Each fold completed all 300 epochs (0–299), with
300 complete saved prediction sets and retained best-CER, best-WER and latest
checkpoints. Independently recomputed the selected-epoch CER/WER from saved
predictions and confirmed validation labels exactly match dataset annotations.

All five saved configs differ only in `idx_fold`: BLConv-B + BiLSTM-B,
13 channels at 100 Hz, 60 character classes including blank, batch 64,
300 epochs, learning rate 0.001, 30-epoch warmup, augmentation enabled,
no concatenation, seed 42, full datasets, and CUDA mixed precision. Each starts
with `checkpoint: null`; the CV launcher runs a fresh Python process per fold.
Train/validation writer sets are disjoint in every fold. Core saved settings
also match the earlier OnHW WI fold-0 baseline.

### Independent best validation metrics

| Fold | Run ID | Train samples | Validation samples | Best CER (%) | CER epoch | Best WER (%) | WER epoch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `20261010155328` | 19907 | 5292 | 15.60411400 | 244 | 27.94784580 | 269 |
| 1 | `20261010173703` | 20078 | 5121 | 1.80383719 | 271 | 6.95176723 | 260 |
| 2 | `20261010192827` | 20202 | 4997 | 2.10158263 | 268 | 7.10426256 | 270 |
| 3 | `20261010211425` | 20520 | 4679 | 13.90545397 | 251 | 24.42829664 | 251 |
| 4 | `20261010230222` | 20089 | 5110 | 3.11972109 | 241 | 9.80430528 | 237 |
| **Unweighted mean** | — | — | — | **7.30694178** | — | **15.24729550** | — |
| **Fold standard deviation (population, ddof=0)** | — | — | — | 6.12039494 | — | 9.05920170 | — |

Epochs are zero-based. Best CER and best WER are independent validation minima;
they generally correspond to different checkpoints. Using the best-CER
checkpoint for both metrics instead gives mean CER 7.30694178% and mean
WER 15.38229305%. The final-epoch means are CER
7.49877830% and WER
15.56679715%.

### Paper comparison

[TVA paper, Appendix B Table 3](https://arxiv.org/html/2603.16883v1)
reports the WI character/no-concatenation baseline at **7.41% CER / 15.40% WER**.
Our unweighted fold means are lower by 0.10305822 CER percentage points
and 0.15270450 WER points. WER averaged at the best-CER checkpoint is
15.38229305%, also close to the reported 15.40%.

This is a close aggregate reproduction and supports consistency of the WI
baseline setup. It does not establish byte-identical runs or environment
identity; the paper does not provide its per-fold results or exact checkpoint
selection rule here. Large fold variability is retained in the report rather
than inferred to be a pipeline failure. Complete the corresponding five-fold
WD character baseline to assess that protocol separately. No new recognition
training was launched and no tokenizer files were changed during verification.

### Saved evidence hashes

Hashes cover saved configs, epoch metrics, logs and complete prediction files;
paths are repository-relative. Checkpoint files were confirmed present but
were not reserialized or modified.

| File | SHA-256 |
| --- | --- |
| `results/thesis/baselines/B0_char_wi_rh_cv_workstation/0/train_20261010155328.json` | `1524751085ec78526d4309d42b0d4e79cc56274e86c0ef63e88c2972abda3aff` |
| `results/thesis/baselines/B0_char_wi_rh_cv_workstation/0/train_20261010155328.log` | `ecbf881ba387f5332b4e2eb1ec42c68124d5c65780cb7dd584bf63ef7d8238a9` |
| `results/thesis/baselines/B0_char_wi_rh_cv_workstation/0/train_20261010155328.yaml` | `268c94be26222e8b4e605734fa0f764a9816d4c9d7f7994f9d13fd68babfe7c4` |
| `results/thesis/baselines/B0_char_wi_rh_cv_workstation/0/train_preds_20261010155328.json` | `0106bb57a1c03a227ba0836edf2517172644a92f340bf2bdbc6d37710db85f5f` |
| `results/thesis/baselines/B0_char_wi_rh_cv_workstation/1/train_20261010173703.json` | `60ad42438f862d76da108e9076d84416eb594cf5efde1709d13edfffe517020b` |
| `results/thesis/baselines/B0_char_wi_rh_cv_workstation/1/train_20261010173703.log` | `26b94cf70f78246f79fe41f0b69c2ff24344556e2ea8bdaacce9b8d33d0c6b09` |
| `results/thesis/baselines/B0_char_wi_rh_cv_workstation/1/train_20261010173703.yaml` | `aade00e5709eb4a11ab9cd31dddf4b71ca54658eace31e6a483e209d23186b9c` |
| `results/thesis/baselines/B0_char_wi_rh_cv_workstation/1/train_preds_20261010173703.json` | `e0699dbb473e5bb9a7f75b19e3f33319300b8a3d5d6ea36989744fb42a97f30a` |
| `results/thesis/baselines/B0_char_wi_rh_cv_workstation/2/train_20261010192827.json` | `48921c0e868d08dc5dad8ed444a83dfabf8aceacdb3e5b279510941b5e46b093` |
| `results/thesis/baselines/B0_char_wi_rh_cv_workstation/2/train_20261010192827.log` | `11a09ce945a062fc0666863cedef48a4479ba6ce0eab352766fcb5290606275e` |
| `results/thesis/baselines/B0_char_wi_rh_cv_workstation/2/train_20261010192827.yaml` | `3e37a3d0ce4d50142e765e3826fb90cf30bb0d83a10aa3a4b8ae1c832274fd1f` |
| `results/thesis/baselines/B0_char_wi_rh_cv_workstation/2/train_preds_20261010192827.json` | `5e0960096cedb9ea07d8a446125ec6df977da42cd741d57839b8d8addb50075b` |
| `results/thesis/baselines/B0_char_wi_rh_cv_workstation/3/train_20261010211425.json` | `640079e1e150b3eaa566719c99e642ae59bd2b64f43b0a94ae138f1b23ddfac9` |
| `results/thesis/baselines/B0_char_wi_rh_cv_workstation/3/train_20261010211425.log` | `2d7304d82dd14910a893cf7553b9ba709041404ead691e06be1710e08a537b02` |
| `results/thesis/baselines/B0_char_wi_rh_cv_workstation/3/train_20261010211425.yaml` | `9138e7c323a4445f65e321586adc2dea2faa8664376894c819a3bae32159aa70` |
| `results/thesis/baselines/B0_char_wi_rh_cv_workstation/3/train_preds_20261010211425.json` | `1fa8ce646ee483425ae5b65b4960314d517def633aa0c9e2f0944c80ad259f08` |
| `results/thesis/baselines/B0_char_wi_rh_cv_workstation/4/train_20261010230222.json` | `6ea609f78c4029494e796f1f8460acf9c40bdb21fcf73f03dcddfb7b8934d7b9` |
| `results/thesis/baselines/B0_char_wi_rh_cv_workstation/4/train_20261010230222.log` | `fb97f611f3c57fbfb8252eea9db7d1d90a195a18a1438668124c85551514fb61` |
| `results/thesis/baselines/B0_char_wi_rh_cv_workstation/4/train_20261010230222.yaml` | `d0ddc54ce3c8e03638a60545b7b7a40548b1369aebf09af180af4602220e0016` |
| `results/thesis/baselines/B0_char_wi_rh_cv_workstation/4/train_preds_20261010230222.json` | `2df9a35eb50e23b0e7217d8b6f03af48c2bc53a5d54e83e12ae795034d8a0510` |

## 2026-10-11 — OnHW WD/WI character baseline: combined five-fold results

Both right-handed OnHW-Words500 character-baseline CV runs are complete under
`results/thesis/baselines/B0_char_wi_rh_cv_workstation/` and
`results/thesis/baselines/B0_char_wd_rh_cv_workstation/`. All ten folds contain
300 consecutive epochs (0–299). Each saved configuration matches its CV YAML
after substituting the fold index. Best-CER and latest checkpoints are present
for every fold. These results are separate from the ED experiments.

The launch configs are `configs/thesis/b0_char_wi_rh_cv.yaml` and
`configs/thesis/b0_char_wd_rh_cv.yaml`. Shared settings are BLConv-B + BiLSTM-B,
13 input channels, 60 character classes including CTC blank, batch size 64,
300 epochs, learning rate 0.001, 30-epoch warmup, standard augmentation enabled,
no concatenation (`num_concat: 0`), seed 42, and fresh initialization
(`checkpoint: null`). The configs differ only in dataset/tokenizer/output paths.

### Paired metrics at the best-CER epoch

For each fold, select the lowest validation CER and report both CER and WER
from that same epoch, following `evaluate.py:get_mean_std_cv`. Epoch indices
are zero-based. Aggregate values are equal-weight means over five folds;
standard deviations use the population convention (`ddof=0`). This convention
is explicit and does not assume the paper disclosed the same selection rule.

| Split | Fold | Run ID | Selected epoch | Validation samples | CER (%) | WER (%) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| WI | 0 | `20261010155328` | 244 | 5292 | 15.60411400 | 28.28798186 |
| WI | 1 | `20261010173703` | 271 | 5121 | 1.80383719 | 6.97129467 |
| WI | 2 | `20261010192827` | 268 | 4997 | 2.10158263 | 7.20432259 |
| WI | 3 | `20261010211425` | 251 | 4679 | 13.90545397 | 24.42829664 |
| WI | 4 | `20261010230222` | 241 | 5110 | 3.11972109 | 10.01956947 |
| WD | 0 | `20261011113536` | 259 | 5036 | 12.48992183 | 35.56393963 |
| WD | 1 | `20261011131746` | 271 | 5039 | 13.03032340 | 45.24707283 |
| WD | 2 | `20261011145904` | 233 | 5039 | 21.29301274 | 57.43203016 |
| WD | 3 | `20261011164301` | 258 | 5041 | 14.34185472 | 41.73775045 |
| WD | 4 | `20261011182730` | 286 | 5038 | 12.54794328 | 41.98094482 |

### Aggregate comparison with the paper

[TVA paper, Appendix B Table 3](https://arxiv.org/html/2603.16883v1)
reports the character baseline without concatenation (C0). Values below are
percentages; differences are ours minus paper in percentage points.

| Split | Our CER mean ± SD | Paper CER | CER difference | Our WER mean ± SD | Paper WER | WER difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WI | 7.30694178 ± 6.12039494 | 7.41 | -0.10305822 | 15.38229305 ± 9.10790737 | 15.40 | -0.01770695 |
| WD | 14.74061119 ± 3.34339505 | 14.86 | -0.11938881 | 44.39234758 ± 7.23279217 | 45.10 | -0.70765242 |

The initial WI fold-0 discrepancy is resolved at the five-fold aggregate:
WI folds 0 and 3 have substantially higher errors than folds 1, 2 and 4.
Our WI mean is 7.31% CER / 15.38% WER versus 7.41% / 15.40% in the paper;
WD is 14.74% / 44.39% versus 14.86% / 45.10%. This supports a close aggregate
reproduction of both character baselines; it does not establish identical
dataset bytes, runtime environments, or per-fold paper results. The earlier
WI-only entry remains a historical record; its request to complete WD is now
satisfied by this entry.

Independent best-WER minima remain separate: their five-fold means are
15.24729550% for WI and 44.26136447% for WD. In WI fold 0, the independent
27.94784580% WER occurs at epoch 269, whereas the paired best-CER result is
28.28798186% WER at epoch 244. Do not mix these selection conventions.

### Verification and saved evidence

All ten paired CER/WER values were independently recalculated using `jiwer`
from the saved validation labels and selected-epoch predictions and matched
the recorded metrics within 1e-12 (fractional error rates). Original configs,
logs, prediction files and checkpoints were preserved. No recognition training
was launched and no tokenizer or training configuration was changed.

The machine-readable summary is
`results/thesis/baselines/onhw_char_cv_summary_20261011.json`. It records
selected epochs, sample counts, independent WER minima, aggregate statistics,
paper differences, and the original metrics paths and SHA-256 hashes.
WI evidence hashes are retained in the preceding WI-only section. Additional
WD evidence hashes are recorded below; all paths are repository-relative.

| File | SHA-256 |
| --- | --- |
| `results/thesis/baselines/B0_char_wd_rh_cv_workstation/0/train_20261011113536.json` | `f7a43fbe9ce981bcddab9f2338731aa72e3ccdeb42362a665a17eea26dd56213` |
| `results/thesis/baselines/B0_char_wd_rh_cv_workstation/0/train_20261011113536.log` | `2d2de3dd3703456cc399137794cdcbed2fc404db52e6289233d50a62e23d6f03` |
| `results/thesis/baselines/B0_char_wd_rh_cv_workstation/0/train_20261011113536.yaml` | `55195b4733736079adef2620f8ca8bb2be5fdac240b2be2cefcc9bcd78d9c795` |
| `results/thesis/baselines/B0_char_wd_rh_cv_workstation/0/train_preds_20261011113536.json` | `29d259436c08288da3e3216ef7002738bca78b856416b5926708d561d296fc52` |
| `results/thesis/baselines/B0_char_wd_rh_cv_workstation/1/train_20261011131746.json` | `20f2ce04abc69c5d0c3c82fbc33715f5a94ee875736e15ed8f34ac3322388dbd` |
| `results/thesis/baselines/B0_char_wd_rh_cv_workstation/1/train_20261011131746.log` | `89906eec182d7f59dd3a6f518868dd4b8f25a8a50cf7bce0e8e5efd0ecd6bdba` |
| `results/thesis/baselines/B0_char_wd_rh_cv_workstation/1/train_20261011131746.yaml` | `d779dcb59d6ec4e20592b76d86377486a4b5893b9882b4beb83b9876cd1fbd4b` |
| `results/thesis/baselines/B0_char_wd_rh_cv_workstation/1/train_preds_20261011131746.json` | `5adaf192aba8dd7ce5d06f1a0046b51591d64090fdf45c3adeb286f17c7012ec` |
| `results/thesis/baselines/B0_char_wd_rh_cv_workstation/2/train_20261011145904.json` | `0f8c8f347f9782e3babefc0f09d1d75a0f8b0d739fc1c0d237faf17e65a5abd6` |
| `results/thesis/baselines/B0_char_wd_rh_cv_workstation/2/train_20261011145904.log` | `bc2f42d59abcd8d3bf902469f0acf304aaf62aaff89fbd45bf10568cfdb958a8` |
| `results/thesis/baselines/B0_char_wd_rh_cv_workstation/2/train_20261011145904.yaml` | `9cc619fd58ccd4ffa5967bd6449fc8c542de8495422a5dc7ab7c7a3d536ab8fd` |
| `results/thesis/baselines/B0_char_wd_rh_cv_workstation/2/train_preds_20261011145904.json` | `de19df31f0fbf7c0dd690814186ea2e6fdc8b342e9cecd5121bc2b280427eef4` |
| `results/thesis/baselines/B0_char_wd_rh_cv_workstation/3/train_20261011164301.json` | `eb63a4b471ea6aa0301c3f5a1b94167ee2e3be9fe64d47d30f47d6f95c464e25` |
| `results/thesis/baselines/B0_char_wd_rh_cv_workstation/3/train_20261011164301.log` | `4706b31df5e627de38517f4e985275fad58494e251c9516c3c506828cb04b903` |
| `results/thesis/baselines/B0_char_wd_rh_cv_workstation/3/train_20261011164301.yaml` | `28c9a9786dd297a7667d78ec07ccf7bef832d4ed0f2a26c92d0566158264316b` |
| `results/thesis/baselines/B0_char_wd_rh_cv_workstation/3/train_preds_20261011164301.json` | `b04ffe14d892e4844e032cd4ea35b52f90039d0c8fcc89a9fd328783b65d2e5f` |
| `results/thesis/baselines/B0_char_wd_rh_cv_workstation/4/train_20261011182730.json` | `9099defc7d6c1d193a9d0e7e9c928eeb841f9a3b3bd031a3b99bf70ef414217d` |
| `results/thesis/baselines/B0_char_wd_rh_cv_workstation/4/train_20261011182730.log` | `1a3851d77584fdee09e511ac4f79c359ac54aa218bc63f1e456558c08fd106e1` |
| `results/thesis/baselines/B0_char_wd_rh_cv_workstation/4/train_20261011182730.yaml` | `50879d55b65ea4402fa90c65ea8ead19963c644404c4bdb94249aef38d4a2553` |
| `results/thesis/baselines/B0_char_wd_rh_cv_workstation/4/train_preds_20261011182730.json` | `d501401c720b75f18bc6d885130440e40446bd60892c54f3b67dda09b7d2b613` |


## B0 character baseline — WD/RH fold 0

### Setup

- Date completed: 2026-08-02
- Dataset: OnHW-Words500, writer-dependent, right-handed, fold 0
- Method: raw 13-channel IMU to character-level CTC labels
- Architecture: BLConv-B + BiLSTM-B
- Seed: 42
- Epochs: 300 (epochs 0–299)
- Batch size: 64
- Training machine: WSL laptop with NVIDIA GeForce RTX 4060
- Configuration: `configs/thesis/b0_char_wd_rh.yaml`

### Best validation results

| Metric | Value | Epoch |
| --- | ---: | ---: |
| Levenshtein distance | 0.722597 | 286 |
| Character error rate | 0.127563 (12.76%) | 286 |
| Word error rate | 0.359809 (35.98%) | 289 |
| Average reference length | 5.664615 characters | Not optimized |

The original paper's WD character result is aggregated across five folds, so
it must not be directly compared with this single-fold value.

### Artifacts and caveats

- The complete run directory was archived and backed up by the researcher.
- `latest.pth` and the epoch-299 milestone checkpoint were retained.
- This run preceded automatic best-CER/best-WER checkpoint saving. Metrics and
  predictions for epochs 286 and 289 are preserved, but their exact model
  weights are not. The epoch-299 model remains available for reproducibility.
- Backup archive checksum: not yet recorded in this log.

## B0 character baseline — WI/RH fold 0

### Setup

- Date completed: 2026-08-02
- Dataset: OnHW-Words500, writer-independent, right-handed, fold 0
- Method: raw 13-channel IMU to character-level CTC labels
- Architecture: BLConv-B + BiLSTM-B
- Seed: 42
- Epochs: 300 (epochs 0–299)
- Batch size: 64
- Training machine: WSL laptop with NVIDIA GeForce RTX 4060
- Configuration: `configs/thesis/b0_char_wi_rh.yaml`

### Best validation results

| Metric | Value | Epoch |
| --- | ---: | ---: |
| Levenshtein distance | 0.851474 | 244 |
| Character error rate | 0.156041 (15.60%) | 244 |
| Word error rate | 0.279478 (27.95%) | 269 |
| Average reference length | 5.456727 characters | Not optimized |

These are single-fold development results. They must not be presented as the
final writer-independent result, which will require the agreed five-fold
evaluation.

### Artifacts

- The run used automatic validation-selected checkpoint saving.
- `best_cer.pth` from epoch 244 and `best_wer.pth` from epoch 269 are retained
  for recognition comparison, while
  `latest.pth` remains the resumable end-of-training checkpoint.
- The complete run directory should be archived.
- Backup archive checksum: not yet recorded in this log.

