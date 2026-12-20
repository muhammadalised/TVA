# Thesis Experiment Overview

This file is the master index and current summary of all active thesis
experiments. Every result links to its source metric JSON and detailed
provenance log under [`docs/experiments/`](experiments/).

**Metric rule:** unless noted otherwise, every CER and WER is a percentage from
the **same epoch**, selected by lowest validation CER (earliest epoch on a
tie). Only complete 300-epoch runs (`seed = 42`) are summarized here.

---

## Track and Dataset Matrix

Under [D026](DECISIONS.md#d026--language-specific-construction-and-evaluation)
and [D027](DECISIONS.md#d027--automatic-german-construction-using-validated-scadsai-dtlr-evidence),
tokenizers are built from external handwriting/text corpora and evaluated on
separate IMU recognition datasets:

| Language | Track / Role | Tokenizer Built On | Connectivity Evidence | Evaluated On (Inputs) | Status | Detailed Log |
| --- | --- | --- | --- | --- | --- | --- |
| **English** | Main (`D024/D025`) | `IAM` train (`5,694` lines) | IAM DTLR (`dominant-core-v3`, `145` pairs) | `ED` (`2,550` 7-ch IMU sentences, WD & WI) | Char 5-fold done; Subwords fold 0 done | [english_ed.md](experiments/english_ed.md) |
| **English** | Ablations (`D024/D025`) | `IAM` train (`5,694` lines) | IAM DTLR / text controls | `ED` (`2,550` 7-ch IMU sentences, WD & WI) | Fold 0 done (3 ablations) | [english_ed.md](experiments/english_ed.md) |
| **German** | Main `v2` (`D028`) | `ScaDS.AI` (`4,858` prose lines) | German-finetuned DTLR (`step 9,000`, `145` pairs) | `OnHW-Words500 RH` (`13`-ch IMU words, WD & WI) | `12/12` fold-0 runs done | [german_onhw.md](experiments/german_onhw.md) |
| **German** | Main `v1` (`D027`) | `ScaDS.AI` (`4,858` prose lines) | Zero-shot IAM DTLR (`dominant-core-v3`, `85` pairs) | `OnHW-Words500 RH` (`13`-ch IMU words, WD & WI) | B0 Char 5-fold done; `12/12` fold-0 done | [german_onhw.md](experiments/german_onhw.md) |
| **German** | Pilot & validation | `DHSD` (`200` images / `2,781` manual joins) & `OnHW` train labels | Human manual joins (`15` pairs) | `OnHW-Words500 RH` (`13`-ch IMU words, WD & WI) | 6-way fold-0 pilot done | [german_onhw.md](experiments/german_onhw.md) |
| **Historical** | Retired / Superseded | `IAM+READ`, pre-D024 custom `v1`/`v2` | Retired `READ` / pre-D024 trainers | `OnHW-Words500 RH` / `ED` | Preserved for traceability only | [archive.md](experiments/archive.md) |

---

## 1. English Track (`IAM -> ED`)

- **Tokenizer construction dataset:** IAM training split (`5,694` lines; no ED
  labels read during vocabulary construction).
- **Evaluation dataset:** ED (`2,550` seven-channel 100 Hz IMU sentences from
  `102` writers, `501` unique labels, `78`-character alphabet).
- **Training protocol:** `BLConv-B + BiLSTM-B + CTC`, `300` epochs, batch size
  `32`, `seed = 42`, greedy bigram default (`D024/D025`).

### 1.1 Main Experiments (`IAM -> ED`)

#### Character Baseline — All 5 Folds (`79` classes)

Use the complete `character_{wd,wi}_cv_rerun` series (`ddof=0` population SD).
Detailed log: [2026-10-17 Character 5-fold](experiments/english_ed.md#2026-10-17--english-ed-character-baseline-fresh-wdwi-five-fold-reruns-completed).

| Setting | Fold | CER (%) | WER at best-CER epoch (%) | Selected epoch |
| --- | --- | ---: | ---: | ---: |
| WD | 0 | [15.8473](../results/thesis/ed/character_wd_cv_rerun/0/train_20261016152921.json) | 55.4003 | 247 |
| WD | 1 | [15.5790](../results/thesis/ed/character_wd_cv_rerun/1/train_20261016164333.json) | 52.4794 | 254 |
| WD | 2 | [15.7472](../results/thesis/ed/character_wd_cv_rerun/2/train_20261016175116.json) | 53.2101 | 264 |
| WD | 3 | [16.7436](../results/thesis/ed/character_wd_cv_rerun/3/train_20261016185730.json) | 56.3796 | 205 |
| WD | 4 | [16.0404](../results/thesis/ed/character_wd_cv_rerun/4/train_20261016200528.json) | 55.5556 | 233 |
| **WD** | **Mean ± SD (5/5)** | **15.9915 ± 0.4047** | **54.6050 ± 1.4933** | |
| WI | 0 | [13.7079](../results/thesis/ed/character_wi_cv_rerun/0/train_20261015232734.json) | 42.7318 | 266 |
| WI | 1 | [15.5058](../results/thesis/ed/character_wi_cv_rerun/1/train_20261016003749.json) | 45.1908 | 287 |
| WI | 2 | [10.8769](../results/thesis/ed/character_wi_cv_rerun/2/train_20261016025635.json) | 40.1886 | 291 |
| WI | 3 | [9.7219](../results/thesis/ed/character_wi_cv_rerun/3/train_20261016131221.json) | 35.8730 | 299 |
| WI | 4 | [16.0412](../results/thesis/ed/character_wi_cv_rerun/4/train_20261016141958.json) | 46.0452 | 255 |
| **WI** | **Mean ± SD (5/5)** | **13.1707 ± 2.4955** | **42.0059 ± 3.6851** | |

#### Subword Comparison — Fold 0 (`224` classes = blank + `78` chars + `145` pieces)

Every linguistic baseline below uses `letters_only=True` (merging letter pairs
only, never spaces, digits, or punctuation) so both sides obey the same merge
scope under [D024](DECISIONS.md#d024--freeze-tokenizer-construction-tvas-trainers-plus-allowed-pairs).
Configs: [configs/thesis/ed/subword_comparison/](../configs/thesis/ed/subword_comparison/)
and [configs/thesis/ed/letters_only/](../configs/thesis/ed/letters_only/).
Detailed logs: [Bigram/BPE/Unigram v3](experiments/english_ed.md#2026-11-02--handwriting-v3-bigram-bpe-and-unigram-fold-0-completed)
and [Linguistic Unigram](experiments/english_ed.md#2026-11-01--standard-linguistic-unigram-wdwi-fold-0-completed).

| Tokenizer | Setting | Linguistic (`letters_only=True`) CER (%) | Linguistic WER (%) | Handwriting `v3` CER (%) | Handwriting `v3` WER (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| Bigram | WD | [31.9444](../results/thesis/ed/linguistic_bigram_letters_wd/0/train_20261026201847.json) | 71.8968 | **[26.0665](../results/thesis/ed/handwriting_bigram_v3_wd/0/train_20261102000404.json)** | **66.8726** |
| Bigram | WI | [18.0218](../results/thesis/ed/linguistic_bigram_letters_wi/0/train_20261027151924.json) | 46.5664 | **[16.8772](../results/thesis/ed/handwriting_bigram_v3_wi/0/train_20261102011808.json)** | **45.7644** |
| BPE | WD | [27.9095](../results/thesis/ed/linguistic_bpe_v2_wd/0/train_20261026092230.json) | 68.1085 | **[25.4160](../results/thesis/ed/handwriting_bpe_v3_wd/0/train_20261102023305.json)** | **65.0457** |
| BPE | WI | [17.0961](../results/thesis/ed/linguistic_bpe_v2_wi/0/train_20261026103942.json) | **43.5338** | **[16.7632](../results/thesis/ed/handwriting_bpe_v3_wi/0/train_20261102034657.json)** | 44.1604 |
| Unigram | WD | [29.5310](../results/thesis/ed/linguistic_unigram_v2_wd/0/train_20261101184618.json) | 69.5594 | **[23.8699](../results/thesis/ed/handwriting_unigram_v3_wd/0/train_20261102050157.json)** | **65.1531** |
| Unigram | WI | [18.4140](../results/thesis/ed/linguistic_unigram_v2_wi/0/train_20261101200726.json) | 45.5890 | **[15.3313](../results/thesis/ed/handwriting_unigram_v3_wi/0/train_20261102061619.json)** | **43.0576** |

*Note: All subword comparisons on ED are currently fold 0 only (folds `1..4` pending).*

---

### 1.2 Ablation Studies (`IAM -> ED`, fold 0)

All ablations below build tokenizers on **IAM (`5,694` lines)** and evaluate on **ED fold 0**, reusing the same `Handwriting v3` runs above as the anchor.

#### Ablation A — Bigram Merge Scope (`letters_only=False` vs. `letters_only=True`)

- **Question:** How much of the gap against TVA's unmodified bigram comes from merging spaces and punctuation on sentence-level ED text?
- **Definitions:**
  - **Original unmodified TVA (`letters_only=False`):** TVA's original `BigramTokenizer.train()` on IAM without character-type filtering. Out of `145` learned bigrams, `36` contain spaces (`35`) or punctuation (`3`). This is kept only as a reference for unmodified TVA behavior on sentences, not as the main baseline.
  - **Letters-only primary (`letters_only=True`):** Restricts bigrams to ASCII letter pairs (`D024`), matching the letter-only merge scope of `Handwriting v3`.
- **Detailed log:** [Original TVA audit](experiments/english_ed.md#original-tva-linguistic-bigram-trained-on-iam--notebook-and-pre-training-audit) and [Original TVA results](experiments/english_ed.md#2026-10-04--original-tva-on-iam-ed-fold-0-results-verified).

| Setting | Original unmodified TVA (`letters_only=False`) CER / WER (%) | Letters-only primary (`letters_only=True`) CER / WER (%) | Handwriting `v3` CER / WER (%) |
| --- | ---: | ---: | ---: |
| WD | [35.9557](../results/thesis/ed/tva_original_wd/0/train_20261003230725.json) / 79.7958 | [31.9444](../results/thesis/ed/linguistic_bigram_letters_wd/0/train_20261026201847.json) / 71.8968 | **26.0665 / 66.8726** |
| WI | [20.9312](../results/thesis/ed/tva_original_wi/0/train_20261004001614.json) / 52.6316 | [18.0218](../results/thesis/ed/linguistic_bigram_letters_wi/0/train_20261027151924.json) / 46.5664 | **16.8772 / 45.7644** |

#### Ablation B — Compression-Matched Linguistic Controls *(confounded by vocabulary size)*

- **Question:** Does `Handwriting v3` beat text-only tokenizers solely because it merges fewer letters (lower characters per token)?
- **Design & confound:** Shrink the text-only IAM vocabulary (`62` bigrams / `141` classes, `71` BPE / `150` classes, `36` Unigram / `115` classes) so its IAM characters per token match `Handwriting v3` (`145` pieces / `224` classes). Because this also cuts output classes by `74–109` tokens, vocabulary size confounds compression here and makes the comparison unfair; **Ablation C** below controls both size and compression together for Bigram.
- **Configs & detailed log:** [configs/thesis/ed/compression_matched/](../configs/thesis/ed/compression_matched/), [Bigram matched](experiments/english_ed.md#2026-11-01--ed-fold-0-compression-matched-recognition-results), [BPE/Unigram matched v3](experiments/english_ed.md#2026-11-02--compression-matched-v3-bpe-and-unigram-fold-0-completed).

| Tokenizer | Setting | Linguistic pieces / classes | Matched linguistic CER (%) | Matched linguistic WER (%) | Handwriting `v3` (224 cls) CER (%) | Handwriting `v3` WER (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Bigram | WD | 62 / 141 | **[22.8848](../results/thesis/ed/linguistic_bigram_matched_v2_wd/0/train_20261031163351.json)** | **64.4277** | 26.0665 | 66.8726 |
| Bigram | WI | 62 / 141 | [17.1736](../results/thesis/ed/linguistic_bigram_matched_v2_wi/0/train_20261031224705.json) | 46.1905 | **16.8772** | **45.7644** |
| BPE | WD | 71 / 150 | **[24.3884](../results/thesis/ed/linguistic_bpe_matched_v3_wd/0/train_20261102151215.json)** | **64.6964** | 25.4160 | 65.0457 |
| BPE | WI | 71 / 150 | **[16.5990](../results/thesis/ed/linguistic_bpe_matched_v3_wi/0/train_20261102162636.json)** | 44.7619 | 16.7632 | **44.1604** |
| Unigram | WD | 36 / 115 | **[21.0747](../results/thesis/ed/linguistic_unigram_matched_v3_wd/0/train_20261102174155.json)** | **61.2305** | 23.8699 | 65.1531 |
| Unigram | WI | 36 / 115 | [15.6870](../results/thesis/ed/linguistic_unigram_matched_v3_wi/0/train_20261102185535.json) | 44.1103 | **15.3313** | **43.0576** |

#### Ablation C — Size- and Compression-Matched Bigram Draws

- **Question:** When vocabulary size (`145` letter bigrams, `224` classes) and IAM compression (`~1.335293` chars/token) are **both** matched, does connectivity-based pair selection still beat frequency-weighted selection?
- **Design:** Three frequency-weighted draws (vocabulary seeds `2, 3, 4`; recognizer seed `42`) from the `389` eligible IAM letter pairs (`n >= 20`), greedy segmentation.
- **Configs & detailed log:** [configs/thesis/ed/size_and_compression_matched/](../configs/thesis/ed/size_and_compression_matched/) and [2026-11-03 Drawn bigrams](experiments/english_ed.md#2026-11-03--size-and-compression-matched-bigram-draws-completed).

| Draw (vocab seed) | Setting | Drawn linguistic CER (%) | Drawn linguistic WER (%) | Handwriting `v3` CER (%) | Handwriting `v3` WER (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 (seed 2) | WD | [26.8489](../results/thesis/ed/linguistic_bigram_drawn0_wd/0/train_20261103092340.json) | 68.5116 | **26.0665** | **66.8726** |
| 0 (seed 2) | WI | [17.8804](../results/thesis/ed/linguistic_bigram_drawn0_wi/0/train_20261103103617.json) | 47.7694 | **16.8772** | **45.7644** |
| 1 (seed 3) | WD | [26.4153](../results/thesis/ed/linguistic_bigram_drawn1_wd/0/train_20261103115048.json) | 67.1413 | **26.0665** | **66.8726** |
| 1 (seed 3) | WI | [17.0414](../results/thesis/ed/linguistic_bigram_drawn1_wi/0/train_20261103130413.json) | 46.0902 | **16.8772** | **45.7644** |
| 2 (seed 4) | WD | [27.2402](../results/thesis/ed/linguistic_bigram_drawn2_wd/0/train_20261103141840.json) | 67.9205 | **26.0665** | **66.8726** |
| 2 (seed 4) | WI | [17.9169](../results/thesis/ed/linguistic_bigram_drawn2_wi/0/train_20261103153222.json) | 47.5439 | **16.8772** | **45.7644** |

---

## 2. German Track (`ScaDS.AI / DHSD -> OnHW-Words500 RH`)

- **Evaluation dataset (all German runs):** Right-handed **OnHW-Words500**
  (`13`-channel 100 Hz IMU word recordings, `60`-class base alphabet including
  CTC blank, WD & WI 5-fold splits).
- **Training protocol:** `BLConv-B + BiLSTM-B + CTC`, `300` epochs, batch size
  `64`, `seed = 42`.

### 2.1 Main Experiments (`ScaDS.AI -> OnHW-Words500 RH`)

- **Tokenizer construction dataset:** **ScaDS.AI** (`4,858` exact-dimension
  clean modern German prose lines across `370` pages; zero OnHW labels used)
  under [D027](DECISIONS.md#d027--automatic-german-construction-using-validated-scadsai-dtlr-evidence).
- **Connectivity evidence:** Zero-shot IAM DTLR (`checkpoint1799.pth`) +
  `dominant-core-v3` (`172,077` edges; `85` allowed pairs with `min_count = 20`
  and `exact_alignment_connected_rate >= 0.40`).

#### `B0` Character Baseline — All 5 Folds (`60` classes)

Complete `cv_workstation` series (`ddof=0` population SD).
Detailed log: [2026-10-11 OnHW B0 5-fold](experiments/german_onhw.md#2026-10-11--onhw-wdwi-character-baseline-combined-five-fold-results).

| Setting | Fold | CER (%) | WER at best-CER epoch (%) | Selected epoch |
| --- | --- | ---: | ---: | ---: |
| WD | 0 | [12.4899](../results/thesis/baselines/B0_char_wd_rh_cv_workstation/0/train_20261011113536.json) | 35.5639 | 259 |
| WD | 1 | [13.0303](../results/thesis/baselines/B0_char_wd_rh_cv_workstation/1/train_20261011131746.json) | 45.2471 | 271 |
| WD | 2 | [21.2930](../results/thesis/baselines/B0_char_wd_rh_cv_workstation/2/train_20261011145904.json) | 57.4320 | 233 |
| WD | 3 | [14.3419](../results/thesis/baselines/B0_char_wd_rh_cv_workstation/3/train_20261011164301.json) | 41.7378 | 258 |
| WD | 4 | [12.5479](../results/thesis/baselines/B0_char_wd_rh_cv_workstation/4/train_20261011182730.json) | 41.9809 | 286 |
| **WD** | **Mean ± SD (5/5)** | **14.7406 ± 3.3434** | **44.3923 ± 7.2328** | *(Paper: 14.86 / 45.10)* |
| WI | 0 | [15.6041](../results/thesis/baselines/B0_char_wi_rh_cv_workstation/0/train_20261010155328.json) | 28.2880 | 244 |
| WI | 1 | [1.8038](../results/thesis/baselines/B0_char_wi_rh_cv_workstation/1/train_20261010173703.json) | 6.9713 | 271 |
| WI | 2 | [2.1016](../results/thesis/baselines/B0_char_wi_rh_cv_workstation/2/train_20261010192827.json) | 7.2043 | 268 |
| WI | 3 | [13.9055](../results/thesis/baselines/B0_char_wi_rh_cv_workstation/3/train_20261010211425.json) | 24.4283 | 251 |
| WI | 4 | [3.1197](../results/thesis/baselines/B0_char_wi_rh_cv_workstation/4/train_20261010230222.json) | 10.0196 | 241 |
| **WI** | **Mean ± SD (5/5)** | **7.3069 ± 6.1204** | **15.3823 ± 9.1079** | *(Paper: 7.41 / 15.40)* |

#### ScaDS.AI `v2` Subword Comparison (`D028`, German-finetuned DTLR, `K = 145`) — Fold 0 (`12/12` runs complete)

Configs: [configs/thesis/onhw/scadsai_v2_subword_comparison/](../configs/thesis/onhw/scadsai_v2_subword_comparison/).
Detailed log: [ScaDS.AI v2 WI complete & 12-run summary](experiments/german_onhw.md#2026-12-17--onhw-fold-0-scadsai-v2-bpe--unigram-wi-results-1212-v2-suite-complete),
[ScaDS.AI v2 Bigram WI](experiments/german_onhw.md#2026-12-16--onhw-fold-0-scadsai-v2-205-class-bigram-wi-results),
[ScaDS.AI v2 WD results](experiments/german_onhw.md#2026-12-15--onhw-fold-0-scadsai-v2-wd-suite-complete-bigram-205--unigram-117--bpe-205),
and [ScaDS.AI v2 build](experiments/german_onhw.md#2026-12-13--scadsai-finetuned-german-dtlr-step-9000-unseen-dhsd-validation-and-frozen-scadsai-v2-tokenizer-suite-k--145).

| Tokenizer | Setting | Classes | Linguistic CER (%) | Linguistic WER (%) | Handwriting CER (%) | Handwriting WER (%) | Delta HW − Ling (CER / WER) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Bigram | WD | 205 | [20.5525](../results/thesis/onhw/scadsai_v2/linguistic_bigram_v2_wd/0/train_20261215183631.json) | 41.7792 | **[18.0566](../results/thesis/onhw/scadsai_v2/handwriting_bigram_v2_wd/0/train_20261215165510.json)** | **40.0318** | **−2.4959 / −1.7474** |
| Bigram | WI | 205 | [16.2205](../results/thesis/onhw/scadsai_v2/linguistic_bigram_v2_wi/0/train_20261216192926.json) | **25.2079** | **[15.8396](../results/thesis/onhw/scadsai_v2/handwriting_bigram_v2_wi/0/train_20261215205323.json)** | 25.7181 | **−0.3809** / +0.5102 |
| BPE | WD | 205 | **[17.1171](../results/thesis/onhw/scadsai_v2/linguistic_bpe_v2_wd/0/train_20261214204844.json)** | 41.3820 | [19.0732](../results/thesis/onhw/scadsai_v2/handwriting_bpe_v2_wd/0/train_20261214190143.json) | **40.8261** | +1.9561 / **−0.5559** |
| BPE | WI | 205 | **[16.0612](../results/thesis/onhw/scadsai_v2/linguistic_bpe_v2_wi/0/train_20261217014122.json)** | 26.2472 | [16.6499](../results/thesis/onhw/scadsai_v2/handwriting_bpe_v2_wi/0/train_20261216234847.json) | **26.1716** | +0.5887 / **−0.0756** |
| Unigram | WD | 117 | **[15.6448](../results/thesis/onhw/scadsai_v2/linguistic_unigram_v2_wd/0/train_20261215150310.json)** | **38.9396** | [16.2127](../results/thesis/onhw/scadsai_v2/handwriting_unigram_v2_wd/0/train_20261215132231.json) | 40.1906 | +0.5679 / +1.2510 |
| Unigram | WI | 117 | [16.5911](../results/thesis/onhw/scadsai_v2/linguistic_unigram_v2_wi/0/train_20261217052702.json) | 27.5510 | **[15.8050](../results/thesis/onhw/scadsai_v2/handwriting_unigram_v2_wi/0/train_20261217033406.json)** | **26.1905** | **−0.7861 / −1.3605** |

*Note: All `12/12` `v2` fold-0 runs completed (`300/300` epochs). Across `v2` (`12` runs), Handwriting beats Linguistic on `3/6` CER (Bigram WD/WI, Unigram WI) and `4/6` WER (Bigram WD, BPE WD/WI, Unigram WI), with Unigram WI setting the lowest subword CER on OnHW WI fold 0 (`15.8050%`). Compression-matched/drawn controls on ScaDS.AI `v2` WD and 5-fold CV (folds `1..4`) remain pending.*

#### ScaDS.AI `v1` Subword Comparison (`D027`, Zero-shot IAM DTLR, `K = 85`) — Fold 0 (`12/12` runs complete)

Configs: [configs/thesis/onhw/scadsai_subword_comparison/](../configs/thesis/onhw/scadsai_subword_comparison/).
Detailed logs: [Bigram](experiments/german_onhw.md#2026-12-07--onhw-fold-0-scadsai-145-class-bigram-results-wi-and-wd-complete),
[BPE](experiments/german_onhw.md#2026-12-08--onhw-fold-0-scadsai-145-class-bpe-results-wi-complete-wd-pending),
[Unigram & 12-run summary](experiments/german_onhw.md#2026-12-10--onhw-fold-0-scadsai-96-class-unigram-results-and-complete-12-run-summary).

| Tokenizer | Setting | Classes | Linguistic CER (%) | Linguistic WER (%) | Handwriting CER (%) | Handwriting WER (%) | Delta HW − Ling (CER / WER) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Bigram | WD | 145 | [21.3237](../results/thesis/onhw/scadsai_v1/linguistic_bigram_v1_wd/0/train_20261207161617.json) | 42.0175 | **[18.0776](../results/thesis/onhw/scadsai_v1/handwriting_bigram_v1_wd/0/train_20261207143515.json)** | **40.2899** | **−3.2461 / −1.7276** |
| Bigram | WI | 145 | **[16.1062](../results/thesis/onhw/scadsai_v1/linguistic_bigram_v1_wi/0/train_20261206213100.json)** | **25.6047** | [16.3902](../results/thesis/onhw/scadsai_v1/handwriting_bigram_v1_wi/0/train_20261206194735.json) | 25.8125 | +0.2840 / +0.2078 |
| BPE | WD | 145 | [17.8427](../results/thesis/onhw/scadsai_v1/linguistic_bpe_v1_wd/0/train_20261209145814.json) | 40.8459 | **[16.2267](../results/thesis/onhw/scadsai_v1/handwriting_bpe_v1_wd/0/train_20261209131729.json)** | **40.0318** | **−1.6160 / −0.8141** |
| BPE | WI | 145 | [16.8369](../results/thesis/onhw/scadsai_v1/linguistic_bpe_v1_wi/0/train_20261208203601.json) | **26.8330** | **[15.9400](../results/thesis/onhw/scadsai_v1/handwriting_bpe_v1_wi/0/train_20261207212433.json)** | 27.0975 | **−0.8969** / +0.2645 |
| Unigram *(neg.)* | WD | 96 | **[15.0594](../results/thesis/onhw/scadsai_v1/linguistic_unigram_v1_wd/0/train_20261210161333.json)** | **39.1183** | [17.4116](../results/thesis/onhw/scadsai_v1/handwriting_unigram_v1_wd/0/train_20261209205150.json) | 40.3495 | +2.3522 / +1.2312 |
| Unigram | WI | 96 | **[16.1270](../results/thesis/onhw/scadsai_v1/linguistic_unigram_v1_wi/0/train_20261209183204.json)** | **27.0975** | [16.2309](../results/thesis/onhw/scadsai_v1/handwriting_unigram_v1_wi/0/train_20261209164907.json) | 27.1731 | +0.1039 / +0.0756 |

*Notes: (1) On Unigram, Hugging Face `UnigramTrainer` on pre-cut German text pruned away core connected pairs (`en`, `ei`) and collapsed from 145 to 96 classes. (2) Compression-matched / drawn controls on ScaDS.AI and 5-fold CV (folds `1..4`) remain pending.*

---

### 2.2 Pilot & Validation (`DHSD -> OnHW-Words500 RH`)

#### Zero-Shot IAM DTLR Human Validation (`2026-12-06`)

Zero-shot IAM DTLR + `dominant-core-v3` evaluated on `2,781` manually labeled
boundaries across `200` DHSD images achieved **90.0% accuracy / κ = 0.7311**
on `2,569` clear boundaries (**90.39% / κ = 0.7475** on `1,499` exact ASCII
pairs; pair-level `r = 0.8788`). Detailed log:
[ScaDS.AI & DHSD validation](experiments/german_onhw.md#2026-12-06--zero-shot-iam-dtlr-validation-on-2781-dhsd-human-joins-and-frozen-scadsai-german-tokenizer-suite).

#### DHSD Manual-Join `75`-Class Bigram Pilot — Fold 0

Compares `15` manually annotated DHSD connected pairs (`dhsd_manual_bigram_v1`)
against `15` external DHSD text-frequency pairs (`dhsd_bigram_v1`) and `15`
in-domain OnHW fold-0 train-only text-frequency pairs
(`onhw_{wi,wd}_bigram_v1`). Every condition has `75` output classes (`60` OnHW
base classes + `15` bigrams). Configs:
[configs/thesis/onhw/dhsd_manual_pilot/](../configs/thesis/onhw/dhsd_manual_pilot/).
Detailed log:
[6-way pilot](experiments/german_onhw.md#2026-12-06--onhw-fold-0-in-domain-75-class-linguistic-bigram-controls-6-way-comparison).

| Setting | External DHSD Linguistic (`dhsd_bigram_v1`) CER / WER (%) | In-domain OnHW Linguistic (`onhw_{wi,wd}_bigram_v1`) CER / WER (%) | DHSD Handwriting (`dhsd_manual_bigram_v1`) CER / WER (%) |
| --- | ---: | ---: | ---: |
| WD | [15.6308](../results/thesis/onhw/dhsd_manual_pilot/linguistic_bigram_v1_wd/0/train_20261203224056.json) / 40.8062 | [16.1426](../results/thesis/onhw/dhsd_manual_pilot/onhw_linguistic_bigram_v1_wd/0/train_20261205234115.json) / 39.6346 | **[15.1015](../results/thesis/onhw/dhsd_manual_pilot/handwriting_bigram_v1_wd/0/train_20261205205113.json) / 38.8205** |
| WI | [16.3002](../results/thesis/onhw/dhsd_manual_pilot/linguistic_bigram_v1_wi/0/train_20261203190741.json) / 27.5132 | [16.3625](../results/thesis/onhw/dhsd_manual_pilot/onhw_linguistic_bigram_v1_wi/0/train_20261205215420.json) / **26.9652** | **[15.9885](../results/thesis/onhw/dhsd_manual_pilot/handwriting_bigram_v1_wi/0/train_20261203172736.json)** / 27.0975 |

---

## 3. Detailed Logs and Historical Archive

- [English Experiment Log (`IAM -> ED`)](experiments/english_ed.md) — full main results, ablations, dataset compatibility audit, and SHA-256 provenance.
- [German Experiment Log (`ScaDS.AI / DHSD -> OnHW-Words500 RH`)](experiments/german_onhw.md) — `B0` 5-fold baselines, `DHSD` validation and 6-way pilot, `ScaDS.AI` 12-run suite, and SHA-256 provenance.
- [Archived and Superseded Runs](experiments/archive.md) — retired `IAM+READ -> OnHW` 419-class DP Bigram runs and superseded pre-D024 ED `v1`/`v2` custom BPE/Unigram records.
