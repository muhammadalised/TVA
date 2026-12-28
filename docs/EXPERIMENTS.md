# Thesis Experiment Overview

This file is the master index and current summary of all active thesis
experiments. Every result links to its detailed provenance log under
[`docs/experiments/`](experiments/) and raw metrics under `results/thesis/`.

**Metric rule:** unless noted otherwise, every CER and WER is a percentage from
the **same epoch**, selected by lowest validation CER (earliest epoch on a
tie). Only complete 300-epoch runs (`seed = 42`) are summarized here.
Five-fold CV tables report equal-weight `mean ± SD` (`ddof = 0`), rounded to
**2 decimal places** for readability; exact 4-decimal values and SHA-256 hashes
are in the per-fold tables in [`english_ed.md`](experiments/english_ed.md) and
[`german_onhw.md`](experiments/german_onhw.md).

---

## Track and Dataset Matrix

Under [D026](DECISIONS.md#d026--language-specific-construction-and-evaluation),
[D027](DECISIONS.md#d027--automatic-german-construction-using-validated-scadsai-dtlr-evidence),
and [D028](DECISIONS.md#d028--upgrade-german-construction-to-scadsai-finetuned-dtlr-v2-evidence-k--145),
tokenizers are built from external handwriting/text corpora and evaluated on
separate IMU recognition datasets:

| Language | Track / Role | Tokenizer Built On | Connectivity Evidence | Evaluated On (Inputs) | Status | Detailed Log |
| --- | --- | --- | --- | --- | --- | --- |
| **English** | Main (`D024/D025`) | `IAM` train (`5,694` lines) | IAM DTLR (`dominant-core-v3`, `145` pairs) | `ED` (`2,550` 7-ch IMU sentences, WD & WI) | **5-fold CV done** (`10` char + `70` subword) | [english_ed.md](experiments/english_ed.md) |
| **English** | Drawn-bigram control | `IAM` train (`5,694` lines) | 3 size+comp.-matched draws (`145` pairs) | `ED` (`2,550` 7-ch IMU sentences, WD & WI) | **5-fold CV done** (`30` folds) | [english_ed.md](experiments/english_ed.md) |
| **English** | Fold-0 ablations | `IAM` train (`5,694` lines) | IAM DTLR / text controls | `ED` (`2,550` 7-ch IMU sentences, WD & WI) | Fold 0 done (Ablations A, B, C) | [english_ed.md](experiments/english_ed.md) |
| **German** | Main `v2` (`D028`) | `ScaDS.AI` (`4,858` prose lines) | German-finetuned DTLR (`step 9,000`, `145` pairs) | `OnHW-Words500 RH` (`13`-ch IMU words, WD & WI) | **5-fold CV done** (`10` char + `60` subword) | [german_onhw.md](experiments/german_onhw.md) |
| **German** | Drawn-bigram control `v2` | `ScaDS.AI` (`4,858` prose lines) | 3 size+comp.-matched draws (`145` pairs) | `OnHW-Words500 RH` (`13`-ch IMU words, WD & WI) | **5-fold CV done** (`30` folds) | [german_onhw.md](experiments/german_onhw.md) |
| **German** | Main `v1` (`D027`) | `ScaDS.AI` (`4,858` prose lines) | Zero-shot IAM DTLR (`dominant-core-v3`, `85` pairs) | `OnHW-Words500 RH` (`13`-ch IMU words, WD & WI) | Fold 0 done (`12/12`) | [german_onhw.md](experiments/german_onhw.md) |
| **German** | Pilot & validation | `DHSD` (`200` images / `2,781` manual joins) & `OnHW` train labels | Human manual joins (`15` pairs) | `OnHW-Words500 RH` (`13`-ch IMU words, WD & WI) | Fold-0 6-way pilot done | [german_onhw.md](experiments/german_onhw.md) |
| **Historical** | Retired / Superseded | `IAM+READ`, pre-D024 custom `v1`/`v2` | Retired `READ` / pre-D024 trainers | `OnHW-Words500 RH` / `ED` | Preserved for traceability only | [archive.md](experiments/archive.md) |

---

## 1. English Track (`IAM -> ED`)

- **Tokenizer construction:** IAM training split (`5,694` lines; no ED labels read).
- **Evaluation:** ED (`2,550` seven-channel 100 Hz IMU sentences, `102` writers, `501` unique labels, `78`-character alphabet).
- **Protocol:** `BLConv-B + BiLSTM-B + CTC`, `300` epochs, batch size `32`, `seed = 42`, greedy bigram default (`D024/D025`).

### 1.1 Main 5-Fold CV Results (`IAM -> ED`, folds `0..4`)

All subword runs (`100` folds total) ran on NHR@FAU `tinyx`; Character `B0` (`10` folds) ran on the workstation. **Bold** marks the better score within each matched `Handwriting` vs. `Linguistic` pair (not vs. Character).

| Tokenizer | Variant | #Classes | WD CER | WD WER | WI CER | WI WER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Character** | Baseline (`B0`) | 79 | 15.99 ± 0.40 | 54.61 ± 1.49 | 13.17 ± 2.50 | 42.01 ± 3.69 |
| **Bigram** | Handwriting (`v3`) | 224 | **24.49 ± 0.71** | **64.85 ± 0.99** | **16.78 ± 2.06** | **45.67 ± 2.98** |
| | Linguistic (`letters_only`) | 224 | 30.53 ± 1.83 | 69.98 ± 3.21 | 19.33 ± 2.39 | 49.11 ± 3.15 |
| | *Ref: TVA orig. (all chars)* | 224 | *35.32 ± 1.14* | *80.34 ± 1.71* | *22.10 ± 2.63* | *54.57 ± 3.69* |
| | Drawn 0 (matched comp.) | 224 | 25.99 ± 0.85 | 66.37 ± 1.73 | 17.32 ± 2.08 | 46.10 ± 2.76 |
| | Drawn 1 (matched comp.) | 224 | 26.86 ± 0.65 | 67.81 ± 1.64 | 17.08 ± 2.21 | 45.83 ± 3.01 |
| | Drawn 2 (matched comp.) | 224 | 26.74 ± 1.35 | 67.71 ± 2.51 | 18.28 ± 2.12 | 48.28 ± 2.96 |
| **BPE** | Handwriting (`v3`) | 224 | **25.30 ± 1.11** | **65.50 ± 1.96** | **17.30 ± 2.09** | 46.38 ± 3.02 |
| | Linguistic (`v2`) | 224 | 28.61 ± 1.96 | 67.64 ± 2.90 | 17.92 ± 1.40 | **45.93 ± 1.75** |
| **Unigram** | Handwriting (`v3`) | 224 | **23.68 ± 0.88** | **63.98 ± 1.09** | **15.73 ± 2.13** | **43.72 ± 3.37** |
| | Linguistic (`v2`) | 224 | 29.47 ± 1.48 | 69.35 ± 2.03 | 17.60 ± 2.13 | 45.76 ± 2.87 |

*Detailed logs:* [70-fold scoreboard](experiments/english_ed.md#2026-12-22--ed-5-fold-cv-complete-7070-subword-folds-verified-complete-scoreboard) | [30-fold drawn control](experiments/english_ed.md#2026-12-25--ed-5-fold-cv-size--and-compression-matched-drawn-bigram-control-3030-verified) | [Character 5-fold](experiments/english_ed.md#2026-10-17--english-ed-character-baseline-fresh-wdwi-five-fold-reruns-completed).

#### Paired Differences (`HW − Control`, negative = HW better, fold wins in parens)

| Tokenizer | Comparison | WD Δ CER | WD Δ WER | WI Δ CER | WI Δ WER |
| --- | --- | ---: | ---: | ---: | ---: |
| **Bigram** | HW vs. Linguistic (`letters_only`) | **−6.04 (5/5)** | **−5.13 (5/5)** | **−2.54 (5/5)** | **−3.45 (5/5)** |
| | HW vs. 3-draw avg (matched comp.) | **−2.04 (5/5)** | **−2.45 (4/5)** | **−0.78 (5/5)** | **−1.07 (5/5)** |
| **BPE** | HW vs. Linguistic (`v2`) | **−3.31 (5/5)** | **−2.14 (4/5)** | **−0.62 (3/5)** | +0.44 (2/5) |
| **Unigram** | HW vs. Linguistic (`v2`) | **−5.79 (5/5)** | **−5.37 (5/5)** | **−1.87 (5/5)** | **−2.04 (4/5)** |

---

### 1.2 Earlier Fold-0 Development & Ablation Studies (`IAM -> ED`, fold 0 only)

Single-fold development runs below are kept separate from the 5-fold CV results above. **Bold** marks the best value in each tokenizer block.

#### Fold-0 Main Subword Comparison (`224` classes)

| Tokenizer | Variant | #Classes | WD CER | WD WER | WI CER | WI WER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Bigram** | Handwriting (`v3`) | 224 | **26.07** | **66.87** | **16.88** | **45.76** |
| | Linguistic (`letters_only`) | 224 | 31.94 | 71.90 | 18.02 | 46.57 |
| | *Ref: TVA orig. (all chars)* | 224 | *35.96* | *79.80* | *20.93* | *52.63* |
| **BPE** | Handwriting (`v3`) | 224 | **25.42** | **65.05** | **16.76** | 44.16 |
| | Linguistic (`v2`) | 224 | 27.91 | 68.11 | 17.10 | **43.53** |
| **Unigram** | Handwriting (`v3`) | 224 | **23.87** | **65.15** | **15.33** | **43.06** |
| | Linguistic (`v2`) | 224 | 29.53 | 69.56 | 18.41 | 45.59 |

#### Fold-0 Compression-Matched Controls *(confounded by smaller `#Classes`)*

| Tokenizer | Variant | #Classes | WD CER | WD WER | WI CER | WI WER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Bigram** | Handwriting (`v3`) | 224 | 26.07 | 66.87 | **16.88** | **45.76** |
| | Linguistic matched (`62` pcs) | 141 | **22.88** | **64.43** | 17.17 | 46.19 |
| **BPE** | Handwriting (`v3`) | 224 | 25.42 | 65.05 | 16.76 | **44.16** |
| | Linguistic matched (`71` pcs) | 150 | **24.39** | **64.70** | **16.60** | 44.76 |
| **Unigram** | Handwriting (`v3`) | 224 | 23.87 | 65.15 | **15.33** | **43.06** |
| | Linguistic matched (`36` pcs) | 115 | **21.07** | **61.23** | 15.69 | 44.11 |

#### Fold-0 Size- and Compression-Matched Bigram Draws (`224` classes)

| Tokenizer | Variant (vocab seed) | #Classes | WD CER | WD WER | WI CER | WI WER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Bigram** | Handwriting (`v3`) | 224 | **26.07** | **66.87** | **16.88** | **45.76** |
| | Drawn 0 (seed `2`) | 224 | 26.85 | 68.51 | 17.88 | 47.77 |
| | Drawn 1 (seed `3`) | 224 | 26.42 | 67.14 | 17.04 | 46.09 |
| | Drawn 2 (seed `4`) | 224 | 27.24 | 67.92 | 17.92 | 47.54 |

*Detailed logs:* [Ablation A (original TVA)](experiments/english_ed.md#2026-10-04--original-tva-on-iam-ed-fold-0-results-verified) | [Ablation B (compression-matched)](experiments/english_ed.md#2026-11-02--compression-matched-v3-bpe-and-unigram-fold-0-completed) | [Ablation C (drawn bigrams)](experiments/english_ed.md#2026-11-03--size-and-compression-matched-bigram-draws-completed).

---

## 2. German Track (`ScaDS.AI / DHSD -> OnHW-Words500 RH`)

- **Evaluation:** Right-handed OnHW-Words500 (`13`-channel 100 Hz IMU words, `60`-class base alphabet incl. blank, WD & WI 5-fold splits).
- **Protocol:** `BLConv-B + BiLSTM-B + CTC`, `300` epochs, batch size `64`, `seed = 42`.

### 2.1 Main 5-Fold CV Results (`ScaDS.AI v2 -> OnHW-Words500 RH`, folds `0..4`)

German-finetuned DTLR (`step 9,000`, `K = 145` allowed pairs, [D028](DECISIONS.md#d028--upgrade-german-construction-to-scadsai-finetuned-dtlr-v2-evidence-k--145)). All subword runs (`90` folds total) ran on NHR@FAU `tinyx`; Character `B0` (`10` folds) ran on the workstation (paper reference: WD `14.86 / 45.10`, WI `7.41 / 15.40`). **Bold** marks the better score within each matched `Handwriting` vs. `Linguistic` pair (not vs. Character).

| Tokenizer | Variant | #Classes | WD CER | WD WER | WI CER | WI WER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Character** | Baseline (`B0`) | 60 | 14.74 ± 3.34 | 44.39 ± 7.23 | 7.31 ± 6.12 | 15.38 ± 9.11 |
| **Bigram** | Handwriting (`v2`) | 205 | **22.42 ± 4.82** | **52.57 ± 8.25** | **7.65 ± 6.34** | 14.04 ± 8.44 |
| | Linguistic (`v2`) | 205 | 24.68 ± 5.90 | 53.91 ± 8.96 | 7.72 ± 6.24 | **13.77 ± 8.31** |
| | Drawn 0 (matched comp.) | 205 | 22.51 ± 4.69 | 53.25 ± 8.78 | 7.88 ± 6.62 | 14.16 ± 8.66 |
| | Drawn 1 (matched comp.) | 205 | 21.87 ± 4.89 | 52.82 ± 8.82 | 7.76 ± 6.55 | 14.25 ± 8.89 |
| | Drawn 2 (matched comp.) | 205 | 21.90 ± 4.84 | 52.37 ± 7.88 | 7.58 ± 6.39 | 13.93 ± 8.79 |
| **BPE** | Handwriting (`v2`) | 205 | 22.45 ± 5.39 | 52.83 ± 8.51 | **7.86 ± 6.49** | **14.84 ± 8.89** |
| | Linguistic (`v2`) | 205 | **20.27 ± 4.72** | **51.26 ± 7.89** | 8.01 ± 6.56 | 15.00 ± 8.82 |
| **Unigram** | Handwriting (`v2`) | 117 | 18.18 ± 4.13 | 49.22 ± 7.48 | **7.58 ± 6.36** | **14.75 ± 8.76** |
| | Linguistic (`v2`) | 117 | **18.01 ± 3.96** | **48.10 ± 6.52** | 7.83 ± 6.72 | 14.89 ± 9.35 |

*Detailed logs:* [60-fold scoreboard](experiments/german_onhw.md#2026-12-22--onhw-5-fold-cv-scadsai-v2-117-class-unigram-wd--wi-complete-6060-v2-folds-verified) | [30-fold drawn control](experiments/german_onhw.md#2026-12-26--onhw-5-fold-cv-scadsai-v2-size--and-compression-matched-drawn-bigram-control-3030-verified) | [B0 Character 5-fold](experiments/german_onhw.md#2026-10-11--onhw-wdwi-character-baseline-combined-five-fold-results).

#### Paired Differences (`HW − Control`, negative = HW better, fold wins in parens)

| Tokenizer | Comparison | WD Δ CER | WD Δ WER | WI Δ CER | WI Δ WER |
| --- | --- | ---: | ---: | ---: | ---: |
| **Bigram** | HW vs. Linguistic (`v2`) | **−2.26 (5/5)** | **−1.34 (4/5)** | **−0.07 (4/5)** | +0.28 (2/5) |
| | HW vs. 3-draw avg (matched comp.) | +0.32 (2/5) | **−0.24 (3/5)** | **−0.10 (3/5)** | **−0.07 (2/5)** |
| **BPE** | HW vs. Linguistic (`v2`) | +2.17 (0/5) | +1.57 (1/5) | **−0.15 (3/5)** | **−0.16 (3/5)** |
| **Unigram** | HW vs. Linguistic (`v2`) | +0.17 (3/5) | +1.12 (1/5) | **−0.25 (2W/1T/2L)** | **−0.14 (2/5)** |

---

### 2.2 Earlier Fold-0 Development & Pilot Studies (`OnHW-Words500 RH`, fold 0 only)

#### ScaDS.AI `v2` (`D028`, German-finetuned DTLR, `K = 145`) — Fold 0

| Tokenizer | Variant | #Classes | WD CER | WD WER | WI CER | WI WER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Bigram** | Handwriting (`v2`) | 205 | **18.06** | **40.03** | **15.84** | 25.72 |
| | Linguistic (`v2`) | 205 | 20.55 | 41.78 | 16.22 | **25.21** |
| **BPE** | Handwriting (`v2`) | 205 | 19.07 | **40.83** | 16.65 | **26.17** |
| | Linguistic (`v2`) | 205 | **17.12** | 41.38 | **16.06** | 26.25 |
| **Unigram** | Handwriting (`v2`) | 117 | 16.21 | 40.19 | **15.81** | **26.19** |
| | Linguistic (`v2`) | 117 | **15.64** | **38.94** | 16.59 | 27.55 |

#### ScaDS.AI `v1` (`D027`, Zero-shot IAM DTLR, `K = 85`) — Fold 0

| Tokenizer | Variant | #Classes | WD CER | WD WER | WI CER | WI WER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Bigram** | Handwriting (`v1`) | 145 | **18.08** | **40.29** | 16.39 | 25.81 |
| | Linguistic (`v1`) | 145 | 21.32 | 42.02 | **16.11** | **25.60** |
| **BPE** | Handwriting (`v1`) | 145 | **16.23** | **40.03** | **15.94** | 27.10 |
| | Linguistic (`v1`) | 145 | 17.84 | 40.85 | 16.84 | **26.83** |
| **Unigram** | Handwriting (`v1`, *neg.*) | 96 | 17.41 | 40.35 | 16.23 | 27.17 |
| | Linguistic (`v1`) | 96 | **15.06** | **39.12** | **16.13** | **27.10** |

#### DHSD Manual-Join `75`-Class Bigram Pilot — Fold 0

Zero-shot IAM DTLR + `dominant-core-v3` on `2,781` manually labeled boundaries (`200` DHSD images) achieved **90.0% accuracy / κ = 0.7311** on `2,569` clear boundaries (**90.39% / κ = 0.7475** on `1,499` exact ASCII pairs; pair-level `r = 0.8788`).

| Tokenizer | Variant | #Classes | WD CER | WD WER | WI CER | WI WER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Bigram** | DHSD Handwriting (`manual`) | 75 | **15.10** | **38.82** | **15.99** | 27.10 |
| | DHSD Linguistic (`ext.`) | 75 | 15.63 | 40.81 | 16.30 | 27.51 |
| | OnHW Linguistic (`in-domain`) | 75 | 16.14 | 39.63 | 16.36 | **26.97** |

*Detailed logs:* [v2 fold-0 summary](experiments/german_onhw.md#2026-12-17--onhw-fold-0-scadsai-v2-bpe--unigram-wi-results-1212-v2-suite-complete) | [v1 fold-0 summary](experiments/german_onhw.md#2026-12-10--onhw-fold-0-scadsai-96-class-unigram-results-and-complete-12-run-summary) | [DHSD 6-way pilot](experiments/german_onhw.md#2026-12-06--onhw-fold-0-in-domain-75-class-linguistic-bigram-controls-6-way-comparison).

---

## 3. Detailed Logs and Historical Archive

- [English Experiment Log (`IAM -> ED`)](experiments/english_ed.md) — full 100-fold results, exact 4-decimal per-fold tables, ablations, dataset audit, and SHA-256 provenance.
- [German Experiment Log (`ScaDS.AI / DHSD -> OnHW-Words500 RH`)](experiments/german_onhw.md) — `B0` 5-fold baselines, full 90-fold `v2` results, exact 4-decimal per-fold tables, `DHSD` validation/pilot, `v1` suite, and SHA-256 provenance.
- [Archived and Superseded Runs](experiments/archive.md) — retired `IAM+READ -> OnHW` 419-class DP Bigram runs and superseded pre-D024 ED `v1`/`v2` custom BPE/Unigram records.
