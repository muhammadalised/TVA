# Archived and Superseded Experiment Logs

Back to [Master Experiment Overview](../EXPERIMENTS.md)

This file preserves retired and superseded experiment records verbatim for full traceability:

- **Retired `IAM+READ -> OnHW` track (2026-09-18):** `419`-class DP Bigram runs on OnHW-Words500 RH. `READ` was retired by [D026](../DECISIONS.md#d026--language-specific-construction-and-evaluation) and replaced by `ScaDS.AI -> OnHW` ([D027](../DECISIONS.md#d027--automatic-german-construction-using-validated-scadsai-dtlr-evidence)).
- **Superseded pre-D024 ED runs (2026-10-03 to 2026-10-22):** Custom `v1`/`v2` BPE and Unigram trainers before tokenizer construction was frozen on TVA's own trainers under [D024](../DECISIONS.md#d024--freeze-tokenizer-construction-tvas-trainers-plus-allowed-pairs).

---
## Bigram pipeline smoke validation — WD/RH and WI/RH fold 0

### Setup and result

- Date completed: 2026-09-18
- Conditions: handwriting-aware Bigram and matched linguistic Bigram, each on
  WD/RH and WI/RH fold 0
- Scope: 16 training samples, eight validation samples, one CPU epoch, batch
  size two, seed 42
- Result: all four conditions completed training and validation and saved
  resumable checkpoints.
- Checkpoint verification: all four output heads contain 419 classes;
  `decoder.fc.weight` is `(419, 256)` and `decoder.fc.bias` is `(419,)`.
- Artifacts: `results/thesis/development/smoke_bigram_*/0/`

CER and WER were both 1.0 in every run, which is expected for a single epoch on
16 samples. These values are pipeline diagnostics and must not be reported as
recognition evidence. A subsequent bounded run detected the NVIDIA GeForce RTX
4060 Laptop GPU and successfully exercised CUDA mixed precision for the
handwriting-aware WD condition. The pipeline is therefore cleared for full
fold-0 training.

### Full-data timing measurement

A separate one-epoch timing run used the complete handwriting-aware WD/RH
fold-0 training and validation splits on the RTX 4060. Training took 29
seconds and validation took four seconds. The resulting estimate is about 2
hours 45 minutes for one 300-epoch fold, or about 11 hours for the four fold-0
Bigram conditions run sequentially. This run measures computational cost only;
its one-epoch recognition metrics and checkpoint are not experimental results
and must not be used to initialize a full run.

## Handwriting-aware Bigram — WI/RH fold 0

### Setup

- Date completed: 2026-09-18
- Dataset: OnHW-Words500, writer-independent, right-handed, fold 0
- Tokenizer: frozen IAM+READ handwriting-aware Bigram adapter
- Tokenizer classes: 419 including CTC blank ID 0
- Segmentation: frozen maximum-total-utility dynamic program
- Architecture: BLConv-B + BiLSTM-B + CTC
- Seed: 42
- Epochs: 300 (epochs 0–299)
- Batch size: 64
- Training machine: WSL laptop with NVIDIA GeForce RTX 4060
- Configuration: `configs/thesis/bigram_handwriting_wi_rh.yaml`
- Code commit at training start: `0298374`

### Best validation results

| Metric | Value | Epoch |
| --- | ---: | ---: |
| Levenshtein distance | 0.872260 | 272 |
| Character error rate | 0.159850 (15.99%) | 272 |
| Word error rate | 0.246221 (24.62%) | 274 |
| Average reference length | 5.456727 characters | Not optimized |

The metric optima belong to different checkpoints. At the best-CER checkpoint
(epoch 272), WER is 0.248110 (24.81%). At the best-WER checkpoint (epoch 274),
CER is 0.160266 (16.03%). Do not present the independently best CER and WER as
if they came from one model state.

### Fold-0 character comparison

Compared with the B0 WI/RH character run, independently best WER improves from
27.95% to 24.62%: a 3.33-percentage-point reduction, or an 11.9% relative
error reduction. Independently best CER changes from 15.60% to 15.99%, a
0.38-percentage-point increase. This mixed fold-0 result suggests that the
handwriting-aware labels improve exact-word recognition without improving
character error. It is a development observation, not a final thesis claim.
The matched linguistic Bigram run and all five folds are still required before
attributing the WER change to handwriting-derived pair evidence.

### Interruption, recovery, and artifacts

The first process completed training epoch 233 but stopped before its
validation/checkpoint stage because Tkinter objects from Matplotlib's GUI
backend were destroyed outside the main loop. The intact `latest.pth` from
epoch 232 contained the complete model, optimizer, scheduler, scaler, random,
DataLoader-generator, and metrics states. Training resumed at epoch 233 with
`MPLBACKEND=Agg` and completed epoch 299. Epoch 233 was therefore repeated;
the complete resumed metrics file contains exactly epochs 0–299.

Checkpoint SHA-256 values:

| Checkpoint | Epoch | SHA-256 |
| --- | ---: | --- |
| `best_cer.pth` | 272 | `e8037512f745b2105767ba519cf5118394f8e23fda163ba791a99fea688fdeef` |
| `best_wer.pth` | 274 | `3ee167a19f829a43436f63dfd843368207b160ad13e52f2d828100080438f3d8` |
| `latest.pth` | 299 | `a7beef28b9fd29095f52ec5a8729898280c560d51727c8456f25572abc77d10f` |

The complete run directory is
`results/thesis/bigram/handwriting_wi_rh/0/`. Preserve both logs and resolved
configuration snapshots so the interruption and resume remain auditable.
External backup location and checksum: not yet recorded.

## Matched linguistic Bigram — WI/RH fold 0

### Setup

- Date completed: 2026-09-18
- Dataset: OnHW-Words500, writer-independent, right-handed, fold 0
- Tokenizer: fold-0 training-text frequency Bigram
- Tokenizer classes: 419 including CTC blank ID 0
- Segmentation: matched maximum-total-utility dynamic program
- Architecture: BLConv-B + BiLSTM-B + CTC
- Seed: 42
- Epochs: 300 (epochs 0–299)
- Batch size: 64
- Training machine: WSL laptop with NVIDIA GeForce RTX 4060
- Configuration: `configs/thesis/bigram_linguistic_wi_rh.yaml`
- Code commit at training start: `04ba7f8`

### Best validation results

| Metric | Value | Epoch |
| --- | ---: | ---: |
| Levenshtein distance | 0.871504 | 262 |
| Character error rate | 0.159712 (15.97%) | 262 |
| Word error rate | 0.249055 (24.91%) | 262 |
| Average reference length | 5.456727 characters | Not optimized |

Unlike the handwriting run, both optimized metrics occur in the same epoch-262
checkpoint. The final epoch has CER 16.09% and WER 25.17%.

### Matched WI fold-0 comparison

| Condition | Best CER | Best WER |
| --- | ---: | ---: |
| Character B0 | **15.60%** | 27.95% |
| Matched linguistic Bigram | 15.97% | 24.91% |
| Handwriting-aware Bigram | 15.99% | **24.62%** |

Relative to the character baseline, linguistic Bigram reduces WER by 3.04
percentage points (10.9% relative) but increases CER by 0.37 points. Relative
to linguistic Bigram, handwriting Bigram reduces WER by only 0.28 points
(1.14% relative), while linguistic Bigram has a 0.014-point CER advantage.

At the respective best-WER checkpoints, the two Bigram models were compared on
the same 5,292 validation words. Handwriting was correct on 3,989 and
linguistic on 3,974, a difference of 15 words. They were both correct on 3,769;
handwriting alone was correct on 220, linguistic alone on 205, and both were
wrong on 1,098. An exploratory two-sided exact McNemar/binomial test on the
discordant pairs gives `p = 0.497`. Because checkpoints were selected and
tested on this same validation fold, this is descriptive, post-selection
evidence rather than a confirmatory significance test. Fold 0 does not support
a reliable difference between the two Bigram evidence sources; five-fold
evaluation is required.

### Artifacts

The run completed uninterrupted and its metrics file contains exactly epochs
0–299. All saved checkpoints have 419-output heads and complete resumable
state.

| Checkpoint | Epoch | SHA-256 |
| --- | ---: | --- |
| `best_cer.pth` | 262 | `159451a4df6727429a6bcb70cb2878a5327da98df69d388d4f685385b87b332e` |
| `best_wer.pth` | 262 | `159451a4df6727429a6bcb70cb2878a5327da98df69d388d4f685385b87b332e` |
| `latest.pth` | 299 | `cb88e59cf942185c625012ddeaf18cfacf24d052eac69b6f7fa5184e4a27b5fa` |

The complete run directory is
`results/thesis/bigram/linguistic_wi_rh/0/`. External backup location and
checksum: not yet recorded.

## Handwriting-aware Bigram — WD/RH fold 0

### Setup and results

- Date completed: 2026-09-18
- Dataset: OnHW-Words500, writer-dependent, right-handed, fold 0
- Tokenizer: frozen IAM+READ handwriting-aware Bigram adapter
- Tokenizer classes: 419 including CTC blank ID 0
- Segmentation: frozen maximum-total-utility dynamic program
- Architecture: BLConv-B + BiLSTM-B + CTC
- Seed: 42
- Epochs: 300 (epochs 0–299)
- Batch size: 64
- Training machine: WSL laptop with NVIDIA GeForce RTX 4060
- Configuration: `configs/thesis/bigram_handwriting_wd_rh.yaml`
- Code commit at training start: `04ba7f8`

| Metric | Value | Epoch |
| --- | ---: | ---: |
| Levenshtein distance | 1.146743 | 276 |
| Character error rate | 0.202440 (20.24%) | 276 |
| Word error rate | 0.398729 (39.87%) | 281 |
| Average reference length | 5.664615 characters | Not optimized |

The optima occur in different checkpoints. At epoch 276, WER is 39.95%. At
the best-WER epoch 281, CER is 20.41%. The final epoch has CER 20.45% and WER
40.29%.

### Fold-0 character comparison

The WD/RH character baseline has independently best CER 12.76% and WER 35.98%.
Handwriting Bigram therefore increases CER by 7.49 percentage points (58.7%
relative) and WER by 3.89 points (10.8% relative). At the respective best-WER
checkpoints, handwriting recognizes 3,028 of 5,036 validation words exactly,
versus 3,224 for character—a deficit of 196 words. Character alone is correct
on 469 discordant samples and handwriting alone on 273; an exploratory paired
exact test gives `p = 6.02e-13`.

The paired test is post-selection analysis on the validation fold, not a final
confirmatory test. Nevertheless, the effect is large and clearly negative on
WD fold 0. Together with the positive WI WER change, it is directionally
consistent with the proposal's expectation that handwriting-aware labels may
be more useful for writer-independent recognition. The matched linguistic WD
run and remaining folds are required before attributing this pattern to the
source of Bigram evidence.

### Artifacts

The run completed uninterrupted with exactly epochs 0–299. All checkpoints
have 419-output heads and complete resumable state.

| Checkpoint | Epoch | SHA-256 |
| --- | ---: | --- |
| `best_cer.pth` | 276 | `307c01cfaa7514d217806513800efa55267186338654c2b8714f286b692bbe6c` |
| `best_wer.pth` | 281 | `2d945fee160be6abed5924b8ac9e9c514c2d0190a9381bdcc6077f72105bb967` |
| `latest.pth` | 299 | `3de1f8d35dda39dd230ae30073b652985105db2e4d822d5079359e852323722e` |

The complete run directory is
`results/thesis/bigram/handwriting_wd_rh/0/`. External backup location and
checksum: not yet recorded.

## Matched linguistic Bigram — WD/RH fold 0

### Setup and results

- Date completed: 2026-09-19
- Dataset: OnHW-Words500, writer-dependent, right-handed, fold 0
- Tokenizer: fold-0 training-text frequency Bigram
- Tokenizer classes: 419 including CTC blank ID 0
- Segmentation: matched maximum-total-utility dynamic program
- Architecture: BLConv-B + BiLSTM-B + CTC
- Seed: 42
- Epochs: 300 (epochs 0–299)
- Batch size: 64
- Training machine: WSL laptop with NVIDIA GeForce RTX 4060
- Configuration: `configs/thesis/bigram_linguistic_wd_rh.yaml`
- Code commit at training start: `04ba7f8`

| Metric | Value | Epoch |
| --- | ---: | ---: |
| Levenshtein distance | 1.134035 | 282 |
| Character error rate | 0.200196 (20.02%) | 282 |
| Word error rate | 0.400715 (40.07%) | 278 |
| Average reference length | 5.664615 characters | Not optimized |

The metric optima belong to different checkpoints. At epoch 282, WER is
40.19%. At the best-WER epoch 278, CER is 20.05%. The final epoch has CER
20.18% and WER 40.31%.

### Matched WD fold-0 comparison

| Condition | Best CER | Best WER |
| --- | ---: | ---: |
| Character B0 | **12.76%** | **35.98%** |
| Matched linguistic Bigram | 20.02% | 40.07% |
| Handwriting-aware Bigram | 20.24% | 39.87% |

Relative to character, linguistic Bigram increases CER by 7.26 percentage
points and WER by 4.09 points. Relative to handwriting Bigram, linguistic has
a 0.22-point CER advantage, while handwriting has a 0.20-point WER advantage.

At their respective best-WER checkpoints, handwriting recognizes 3,028 of
5,036 validation words exactly and linguistic recognizes 3,018, a difference
of only ten words. Handwriting alone is correct on 312 discordant samples and
linguistic alone on 302; an exploratory paired exact test gives `p = 0.716`.
Thus fold 0 provides no reliable evidence of a difference between Bigram
evidence sources in WD. Both are substantially worse than character, making a
common effect of the large Bigram label space or segmentation the more
plausible fold-0 interpretation. This is not a final conclusion without the
remaining folds.

### Artifacts

The run completed uninterrupted with exactly epochs 0–299. All checkpoints
have 419-output heads and complete resumable state.

| Checkpoint | Epoch | SHA-256 |
| --- | ---: | --- |
| `best_cer.pth` | 282 | `a9fc407649838426a7b2aceec2f14ae67421b8600f502eb53abe892bed8d684f` |
| `best_wer.pth` | 278 | `891bbaf8c9d49d816a61adfc392f01d30ef88b3d59ba76ce3758a47da62dac18` |
| `latest.pth` | 299 | `18fb40e94e019ff2f843101b6a321ad1ab7f667373f37b8277250f4fec8da9d7` |

The complete run directory is
`results/thesis/bigram/linguistic_wd_rh/0/`. External backup location and
checksum: not yet recorded.


## 2026-10-19 — Matched linguistic BPE/Unigram ED fold 0 completed

Verified all four manually launched recognition runs completed 300 epochs
(0–299), with complete epoch metrics and predictions. Each WD epoch contains
503 validation labels and each WI epoch 525. Saved configs exactly match the
corresponding `configs/thesis/ed/{bpe,unigram}_linguistic_{wd,wi}.yaml` templates.
The runs use the verified extracted ED data and frozen IAM text-only tokenizers.
Their training settings match the completed handwriting counterparts after
accounting for equivalent ZIP/extracted input settings, tokenizer/artifact and
output paths. Both tokenizers retain the pre-evaluation frozen identities:

- BPE ED adapter SHA-256:
  `c757f01c98f9756b190cc82140a3d454b11fe78bcb707a8924ca72634fba16ea`.
- Unigram ED adapter SHA-256:
  `b475f4d8fde5320eba2a0b302c97dfc4efbc0f7246f375a35ff4298062776cab`.

Independently recomputed CER, WER, mean Levenshtein distance and mean reference
length from saved predictions at each selected CER/WER epoch. Validation labels
match the extracted fold-0 annotations exactly. Best-CER and best-WER checkpoints
are present, with evidence hashes below. The earlier BPE WD attempt
`20261019100231` failed during dataset lookup before training and is excluded;
the completed BPE WD run is `20261019101032`.

### Independent best validation scores

| Method | Split | Run ID | Best CER (%) | CER epoch | Best WER (%) | WER epoch |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Linguistic BPE | WD | `20261019101032` | 28.97478199 | 214 | 67.27565825 | 280 |
| Linguistic BPE | WI | `20261019111405` | 18.00811711 | 245 | 45.21303258 | 278 |
| Linguistic Unigram | WD | `20261019121946` | 30.12491162 | 260 | 70.04298764 | 241 |
| Linguistic Unigram | WI | `20261019132426` | 18.71038351 | 279 | 46.59147870 | 264 |

Epochs are zero-based indices. CER and WER are independent validation minima;
they generally come from different checkpoints. They are not a joint score
pair measured at one common checkpoint.

### Metrics at the selected checkpoints

| Method | Split | WER at best-CER epoch (%) | CER at best-WER epoch (%) |
| --- | --- | ---: | ---: |
| bpe | WD | 68.35034927 | 29.39901013 |
| bpe | WI | 45.41353383 | 18.14036208 |
| unigram | WD | 70.41912950 | 30.52557153 |
| unigram | WI | 46.59147870 | 18.92015140 |

### Matched text-only versus handwriting-aware comparison

All values are independent fold-0 validation minima. Improvements are
linguistic error minus handwriting error, in percentage points; positive values
favor handwriting. Handwriting reference results were read from their original
completed run files rather than transcribed from rounded values.

| Method | Split | Linguistic CER (%) | Handwriting CER (%) | CER improvement (pp) | Linguistic WER (%) | Handwriting WER (%) | WER improvement (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bpe | WD | 28.97478199 | 24.45439547 | 4.52038652 | 67.27565825 | 63.40677055 | 3.86888769 |
| bpe | WI | 18.00811711 | 17.17816590 | 0.82995121 | 45.21303258 | 44.73684211 | 0.47619048 |
| unigram | WD | 30.12491162 | 24.06787650 | 6.05703512 | 70.04298764 | 63.78291241 | 6.26007523 |
| unigram | WI | 18.71038351 | 16.84071321 | 1.86967030 | 46.59147870 | 45.41353383 | 1.17794486 |

Handwriting-aware BPE and Unigram have lower CER and WER than their matched
text-only controls on WD and WI fold 0. The gaps are larger on WD. These are
single-fold, seed-42 results; they do not establish a five-fold or statistical
ranking. Connectivity filtering, evidence-based ranking/initialization and the
resulting candidate-pool sizes are combined in the handwriting treatment;
this comparison does not separate those contributions individually. These
text-only controls use our shared custom trainers and are distinct from
original TVA's Hugging Face BPE/Unigram implementations.

### Saved evidence hashes

Paths are repository-relative. Each run's hashes cover its saved configuration,
metrics, log, full predictions and two selected checkpoints.

| File | SHA-256 |
| --- | --- |
| `results/thesis/ed/linguistic_bpe_wd/0/train_20261019101032.yaml` | `c8b2ebc207ae0fe72d44888a56932adeb0bd2124d4c84c20aaee3d1f2f621d4f` |
| `results/thesis/ed/linguistic_bpe_wd/0/train_20261019101032.json` | `d1d26e1f00673a16c18a19022dbae56287bb8f9b0b5d23356848b10f60e52a46` |
| `results/thesis/ed/linguistic_bpe_wd/0/train_preds_20261019101032.json` | `104a31fbfde7ffeb0d4d783285e80208092bc029eedf9006ed46b700e5a6a64f` |
| `results/thesis/ed/linguistic_bpe_wd/0/train_20261019101032.log` | `6bfae4d08328fdc6a362928211a2c9e987a1d2a1e1d79974dae8d5c643e09f69` |
| `results/thesis/ed/linguistic_bpe_wd/0/checkpoints/best_cer.pth` | `dc3b741c2f88c12c3c696b42e0388b4c1f59bbe593f28176c025bd6793a9dbbf` |
| `results/thesis/ed/linguistic_bpe_wd/0/checkpoints/best_wer.pth` | `8152617322db2e04f46ad817e1d78d97ebd38501841661479e5ff11460d79a4a` |
| `results/thesis/ed/linguistic_bpe_wi/0/train_20261019111405.yaml` | `27d5cb448b6fa2fd3f7d69da7d9b771e02c63d820f11c89c56c08f7740a5feaa` |
| `results/thesis/ed/linguistic_bpe_wi/0/train_20261019111405.json` | `35091bf5df4820590be3b55f81f6546b8a3acbfd17aea15d78ebf15f597383c0` |
| `results/thesis/ed/linguistic_bpe_wi/0/train_preds_20261019111405.json` | `d57e78a8a6ba5775e9deb93133490d9c80e2633ff9ba49eda7ba54b271ddc563` |
| `results/thesis/ed/linguistic_bpe_wi/0/train_20261019111405.log` | `41a498c8e88ed4ebc092fc5ef1cf28b65a90ecc9e249536fc36953799ecdd645` |
| `results/thesis/ed/linguistic_bpe_wi/0/checkpoints/best_cer.pth` | `bdf091a1faee40d1ec7714fb2115f1f62e55aa1d3837bdf113b59717bf2e8c3e` |
| `results/thesis/ed/linguistic_bpe_wi/0/checkpoints/best_wer.pth` | `764f4ae32ba569eca60449374a409a260612324d85f7e44518f39a96dc8e987d` |
| `results/thesis/ed/linguistic_unigram_wd/0/train_20261019121946.yaml` | `b38e94b6905cdb64851cfbea21d4ee5b01df0d5f9ec4d9b4b9587e9f627db67f` |
| `results/thesis/ed/linguistic_unigram_wd/0/train_20261019121946.json` | `6f2c9beb3fdca3398b6e0ce9214fb54f5f7dfed01bb4ba04cc61d34611750d35` |
| `results/thesis/ed/linguistic_unigram_wd/0/train_preds_20261019121946.json` | `0933d47934c96cb4aa743fc4dd1f2a886d3bfe3f300d9ae7e5b82c4312e757de` |
| `results/thesis/ed/linguistic_unigram_wd/0/train_20261019121946.log` | `7d56e35591786d02adff82c10dbb619170fc5eefe0f1f8098a2dae0cd98b6721` |
| `results/thesis/ed/linguistic_unigram_wd/0/checkpoints/best_cer.pth` | `643c55b271339b885407c0cf96e79437c4afd91c165aa0f0b762a34b94822e7d` |
| `results/thesis/ed/linguistic_unigram_wd/0/checkpoints/best_wer.pth` | `30d14442240b3383fe7c0dfdc2a5b64474a9917b7931c22986c946355ebee905` |
| `results/thesis/ed/linguistic_unigram_wi/0/train_20261019132426.yaml` | `4932d52b87b37c3c27922842ca0c6dc3c51c1b7ae64769d47b14a615499569dd` |
| `results/thesis/ed/linguistic_unigram_wi/0/train_20261019132426.json` | `db7acebee06e14084126027ea070c211de1ef6154c8dfdd73dc3888764dfa785` |
| `results/thesis/ed/linguistic_unigram_wi/0/train_preds_20261019132426.json` | `66034a7f5737bec1bd8cbffd1fa67651848267743db3feabd39ef965c5e3d233` |
| `results/thesis/ed/linguistic_unigram_wi/0/train_20261019132426.log` | `7fdedae06cc5af4d0f9908c9f3a1ba80e195ef1b8cacb54d88d2199b3963d491` |
| `results/thesis/ed/linguistic_unigram_wi/0/checkpoints/best_cer.pth` | `3d9662c8830c3d0c16a164d470dc45cb8a17790473c65afb57f53a936c790cfd` |
| `results/thesis/ed/linguistic_unigram_wi/0/checkpoints/best_wer.pth` | `c397ac194fb78d28bc449b19eb8b1994cd8e90f5f1111d300f0f0b586b7fa50e` |

Recorded the completed results without modifying datasets, tokenizers, models
or recognition outputs. No recognition training, commit or push was performed
while verifying these scores. Remaining folds are needed for a full matched
cross-validation comparison.

## 2026-10-19 — Original TVA character configs and ED equivalence verified

Generated a standard character JSON through the unchanged original
`tva.tokenizers.CharacterTokenizer.train()` method, using the declared ED
alphabet and temporary fold-count metadata only. No transcription-derived
vocabulary selection occurs. The shared file is
`artifacts/tokenizers/ed/character/ed_characters_v1.json`, SHA-256
`d83bf465262d65246907518d43ff9b4788a54c82a2209868189aecbecd124751`.

Before removing the previous subclass, compared it with the original TVA
instance: all 79 forward/inverse IDs (78 characters plus blank ID 0) match
exactly, as do encodings and decodings for all 5,100 WD/WI label entries,
the full declared alphabet, empty input and punctuation/symbol examples.
The machine-readable result is saved beside the artifact as
`ed_characters_v1.comparison.json`.

Added `configs/thesis/ed/character_tva_wd.yaml` and
`configs/thesis/ed/character_tva_wi.yaml`. They load the standard file and
extracted ED folders, use fold 0, and have separate `character_tva_wd` and
`character_tva_wi` result directories. Their model/training settings match the
existing extracted character CV configs; only artifact/output paths and fold
selection differ. Optional manual recognition commands:

```bash
python main.py -c configs/thesis/ed/character_tva_wd.yaml
python main.py -c configs/thesis/ed/character_tva_wi.yaml
```

Removed the character subclass and factory override. `get_tokenizer('char')`
now returns exactly TVA's original class. Completed ED configs with
`dir_tokenizer: null` remain compatible: `main.load_configured_tokenizer` loads
the shared file and verifies its IDs against the saved categories. Updated
ED preparation/analysis notebooks to use original `.load()`. Existing character
configs and recognition results were preserved. Identical mappings and
encoding/decoding mean no baseline retraining is required.

Validation: 101 unittest cases completed successfully (94 passed, seven optional
skips), including exact class identity, original `.train()` byte reproduction,
legacy config loading and explicit config matching. New configs loaded real
seven-channel extracted train/validation samples and passed five-fold input
preflight. Notebook code parses after normal IPython magic transformation.
Original TVA source, existing frozen artifacts and subword implementation
fingerprints are unchanged. Preserved unrelated user changes. No recognition
training, commit or push was performed.


## 2026-10-22 — ED tokenizer artifacts use TVA-style fold directories

Reorganized the seven current ED tokenizers under
`artifacts/tokenizers/ed/{family}/{method}/{fold}.json`:
`character/char`, `linguistic/{bigram,bpe,unigram}` and
`handwriting/{bigram,bpe,unigram}`. Each method has real `0.json` through `4.json`
files. These are byte-identical copies of its existing frozen tokenizer, not
models fitted separately on ED folds. IAM remains the learned-vocabulary source;
ED supplies only the declared task alphabet. WD and WI share the files.

Updated 14 recognition configs to point to the method directories, the tokenizer
notebook to write `0.json` and publish fold copies, and analysis notebooks/helpers
to resolve the requested fold. Native IAM sources now live inside their method's
`source/` directory. Shared manifests/audits stay at family level; comparison,
provenance and fitting reports accompany the canonical `0.json`. Archived OnHW
and superseded ED tokenizers retain their historical archive layout.

Known paths from both previous artifact layouts redirect to the new locations.
Completed run configs, metrics, checkpoints and historical experiment entries
remain unchanged. CV input validation uses the same resolver as recognition.
No recognition training was started, and no score needs to be replaced.

All existing tokenizer/native-model bytes and their vocabulary IDs, merges,
probabilities and checksums are unchanged. Of the 29 pre-move JSON artifacts,
24 remain byte-identical; the five fitting reports differ only in the recorded
implementation checksum for `training.py`, whose frozen-reference directory
lookup follows the new method folders. Selection/segmentation code is unchanged,
and original `tva/tokenizers.py` remains byte-identical to upstream `cff221c`.

Validation: 103 unittest cases completed (96 passed, seven optional skips),
including all 35 fold files, old saved paths, segmentation/mapping equivalence,
and preservation of conflicting fold destinations. Executed every code cell of
`train_ed_tokenizers.ipynb`: every output reproduced byte for byte. All 14 updated
recognition configs passed five-fold launcher input validation (70 fold inputs),
without launching recognizer training. Changed notebooks passed syntax checks
with normal IPython transformation. No commit or push performed.


## 2026-10-04 — Simplified tokenizer layout and ED notebook

The ED entry point is now train_ed_tokenizers.ipynb: declare categories and
source paths, import classes, call train, and inspect an encoding example.
The original train_tokenizers.ipynb remains unchanged for OnHW. The historical
IAM+READ notebook is now train_onhw_handwriting_tokenizer.ipynb.

Runtime handwriting classes live in tva/handwriting_tokenizers.py. Source
validation, vocabulary preparation, IAM training, and optional audits live
in tva/handwriting/. The old root builder/audit scripts and scattered
handwriting modules were replaced by this package; their consumers were
updated. Original TVA training and segmentation algorithms are unchanged.

Executed the new ED notebook and reproduced the existing tokenizer/provenance
bytes. The relocated full comparison audit reproduced the existing audit
report exactly. Frozen artifacts, recognition configs, and saved results
remain unchanged. No recognition training was launched.

Validation: both simplified notebooks executed successfully; unittest discovery
ran 56 tests (49 passed, 7 skipped for optional external inputs).

### Original TVA tokenizer module restored

Restored tva/tokenizers.py byte for byte from the initial TVA commit cff221c.
All thesis extensions (IAM training wrapper, explicit character alphabet,
handwriting/historical linguistic classes, extended factory, and shared-file
path resolution) live in tva/handwriting_tokenizers.py. Recognition entry
points, the ED notebook, audits, and tests import the extensions there.
Original tokenizer algorithms are inherited or called through the original
factory. Existing configuration keys and artifact formats remain unchanged.

Verified both notebooks and the byte-identical comparison audit after restoring
the upstream file. All 56 tests completed: 49 passed, 7 optional skips.

## 2026-10-08 — Frozen IAM handwriting BPE/Unigram integrated for ED fold 0

Imported the DTLR release described in
`/home/artellisys/DTLR/poc/provenance/iam-handwriting-subwords-v1-freeze.md`.
The original released files and manifest are bundled under
`artifacts/tokenizers/source/` with their exact bytes. DTLR's own frozen loader
validated both sources; its reconstructed release manifest matched the pinned
manifest exactly. No DTLR files were modified.

| Artifact | SHA-256 |
| --- | --- |
| IAM BPE source | `a504c2306200faf6eab98f3feef6f98b81e6e6c6c7f707cf31aa3399a660be47` |
| IAM Unigram source | `af2bc8455afd796367737857f3a36f1deb45f07ec9783a4bbd7f15057f2b9476` |
| Release manifest | `e8b42352a286dde90d6956ae22e92a33d8a94fcf8d251d2ce1cfe224492b6528` |
| ED BPE adapter | `fcf244d112f55fc7e30edde4eaaabda70d282ea193b7834acbdcdac6cbc4c4ea` |
| ED Unigram adapter | `e1628c0d2c30cdc9d05898a848c80bfb055d282cf78d39aa27d6d1a3cf8471f0` |

### Alphabet and inference policy

The separately versioned ED adapters each contain blank ID 0, the 78 declared
ED singleton characters, and all 145 selected IAM pieces: 224 classes, matching
the existing ED bigram comparison. They remove IAM-only singleton `#`, `&`, `*`,
add `%`, `=`, and remap IDs. The source releases remain unchanged at 225 classes.
Only the declared ED alphabet enters adapter construction; no ED label values,
frequencies, folds, or recognition metrics enter vocabulary selection or fitting.

BPE applies the frozen ordered merge list with left-to-right merge application.
Unigram uses the frozen log probabilities and DTLR's Viterbi traversal/tie rule.
No learned score is changed or renormalized. Added `%` and `=` have one forced
singleton arc with score zero. Since all learned multi-character pieces consist
of letters, these symbols cannot join a competing piece. The resulting scores
are inference weights, not a newly normalized ED probability distribution.
Symbols outside the declared alphabet raise an error; encoding never emits blank.

This compares complete tokenizer methods: greedy handwriting bigram, ordered
BPE merges, and Unigram Viterbi. It does not isolate vocabulary membership alone.
All share IAM train evidence, the 145-piece budget and the ED recognition setup.
DTLR thresholds (count 20/rate 0.5), length cap 6 and training settings remain
exploratory. Unigram uses handwriting for candidate eligibility/initialization,
then text likelihood for fitting. Text-only BPE/Unigram controls are separate
future experiments. Fold-0 recognition results remain pending.

### Code and manual runs

`HandwritingBPETokenizer` and `HandwritingUnigramTokenizer` live in
`tva/handwriting_tokenizers.py`; authentication and deterministic preparation
live in `tva/handwriting/subwords.py`. Loading uses the bundled source beside
the adapter and verifies exact adapter reconstruction. No DTLR dependency or
checkout is needed for recognition. `tva/tokenizers.py` remains byte-identical
to initial commit `cff221c`. Earlier artifacts, configs and results are unchanged.

The simple `train_ed_tokenizers.ipynb` now prepares both adapters through `.train()`
and demonstrates encoding. Files are already present; running it is optional.
The call adapts alphabet/IDs and accepts only byte-identical existing outputs;
it does not retrain the released IAM model.

Run manually from the TVA root in the WSL `tva` environment:

```bash
export TVA_ED_DATASET_DIR=/mnt/c/Users/Ali/Downloads/fau-english-dataset
python main.py -c configs/thesis/ed/bpe_handwriting_wd.yaml
python main.py -c configs/thesis/ed/bpe_handwriting_wi.yaml
python main.py -c configs/thesis/ed/unigram_handwriting_wd.yaml
python main.py -c configs/thesis/ed/unigram_handwriting_wi.yaml
```

All four configs have `idx_fold: 0`, 300 epochs, 30 warmup epochs, batch 32,
seed 42, learning rate 0.001, `blconv_b`/`bilstm_b`, seven channels,
augmentation enabled and no concatenation. Apart from tokenizer/file/output
paths they exactly match the existing handwriting bigram WD/WI configs.
Outputs are isolated under `results/thesis/ed/handwriting_{bpe,unigram}_{wd,wi}/`.
`run_ed_matrix.py` retains its existing bigram conditions; use these configs
directly for the new fold-0 runs. No recognition training was launched here.

### Validation

- TVA unittest discovery: 61 tests, 54 passed and 7 optional-input skips.
- The complete tokenizer-preparation notebook executed successfully and
  reproduced all existing tokenizer bytes.
- TVA and DTLR segmentations match exactly on all 5,612 IAM training lines
  covered by the ED alphabet; the other 82 contain IAM-only symbols.
- All 5,100 ED encodings per tokenizer (2,550 records in each of WD and WI)
  decode exactly with no blank. They match reference chunk encoding between
  added forced symbols, including the DTLR BPE merge order/Unigram choices.
- Per unique ED set: BPE uses 83,989 tokens; Unigram uses 84,818 tokens for
  106,087 characters. These are compatibility statistics, not recognition scores.
- Two real samples per train/validation split, WD/WI and tokenizer: all eight
  CPU forward batches output 224 classes and finite CTC loss. No optimizer step,
  checkpoint or recognition result was created.

The frozen compatibility report is
`artifacts/tokenizers/ed_iam_handwriting_subwords_v1.audit.json`.
The existing audit CLI can also recheck either adapter:

```bash
python -m tva.handwriting.audit --tokenizer-kind bpe --adapter artifacts/tokenizers/ed_iam_handwriting_bpe_v1.json
python -m tva.handwriting.audit --tokenizer-kind unigram --adapter artifacts/tokenizers/ed_iam_handwriting_unigram_v1.json
```

## 2026-10-08 — Handwriting BPE ED WD fold 0 completed

The user manually ran `python main.py -c configs/thesis/ed/bpe_handwriting_wd.yaml`.
Verified the supplied best metrics against the saved 300-epoch run (indices
0–299), run tag `20261008183405`, under
`results/thesis/ed/handwriting_bpe_wd/0/`. The log records CUDA mixed precision,
ED `gold_wd.zip` from `/mnt/c/Users/Ali/Downloads/fau-english-dataset/`,
and `HandwritingBPETokenizer` loading the frozen ED BPE adapter. The saved
configuration exactly matches the declared fold-0 config. Model and training
settings match the completed handwriting bigram run; its saved config retains
historical FAU dataset/tokenizer/output names from before the ED rename. Both
logs identify the same WD ZIP archive. All 300 prediction epochs are present,
with 503 validation labels per epoch.

The source release and derived adapter remain the versions frozen before the
run: IAM BPE SHA-256
`a504c2306200faf6eab98f3feef6f98b81e6e6c6c7f707cf31aa3399a660be47`,
ED adapter SHA-256
`fcf244d112f55fc7e30edde4eaaabda70d282ea193b7834acbdcdac6cbc4c4ea`.
No vocabulary or inference policy was changed after seeing recognition results.

### Independent best validation metrics

| WD fold-0 method | Best CER (%) | CER epoch | Best WER (%) | WER epoch |
| --- | --- | --- | --- | --- |
| Character | 15.83313693 | 241 | 54.64803869 | 199 |
| Handwriting bigram | 24.27056328 | 206 | 64.80386889 | 245 |
| Handwriting BPE | 24.45439547 | 185 | 63.40677055 | 261 |
| Original TVA linguistic bigram | 35.95569173 | 191 | 79.23159592 | 224 |

Epochs are zero-based saved indices. Each metric is its own minimum over the
300 epochs; these columns do not describe one common checkpoint. For BPE,
best CER is 0.24454395474899834 at epoch 185, while best WER is
0.6340677055346587 at epoch 261. WER at the best-CER checkpoint is
64.88447071%; CER at the best-WER checkpoint is 24.62408673%. Use the
independent minima when comparing with previous tables; evaluating
`best_cer.pth` will not reproduce the independent minimum WER.

BPE has 0.18383219 percentage points higher CER and 1.39709833 points lower WER
than handwriting bigram. The character baseline still has lower CER and WER.
These are one fold and seed; neither the small CER difference nor the WER
improvement establishes a general ranking. BPE WI and Unigram WD/WI remain
pending in this result report; their manual runs are the next comparison step.

### Saved evidence hashes

All paths below are relative to `results/thesis/ed/handwriting_bpe_wd/0/`.

| File | SHA-256 |
| --- | --- |
| `train_20261008183405.yaml` | `d67db550f66c34f65c6b40de50270e9c5d5f3a74b8b026b878c06bebccc29100` |
| `train_20261008183405.json` | `0b18d45c9d388f4d48d54aa05d9e0f0125797f608381c88b69e1b204a0ba0284` |
| `train_20261008183405.log` | `4b0bb6e8f2a46ac1820a870a6f9231b969e65142c285e85f482fde32ee7f2d4d` |
| `train_preds_20261008183405.json` | `d95fd65bf64f76ef010f0b4bd73321855ba3db2bff09dcb76e8bbab0afc5169c` |
| `checkpoints/best_cer.pth` | `a7ef4e1845f50b39028287d7fd8d6dcacbedb1ba33f54ce91f7c4da89680403f` |
| `checkpoints/best_wer.pth` | `a4e8ab5e32be3bf63e5351e2787293824c1faf1b524edf390671cf255b5663a8` |

## 2026-10-08 — Handwriting BPE ED WI fold 0 completed

Verified the user's reported result against run `20261008194420` under
`results/thesis/ed/handwriting_bpe_wi/0/`. All 300 epochs (0–299) and their
prediction entries are present, with 525 WI validation labels per epoch.
The saved YAML exactly matches `configs/thesis/ed/bpe_handwriting_wi.yaml`.
Model/training hyperparameters match the completed handwriting bigram WI run;
its saved dataset names predate the ED metadata rename. The BPE log confirms
CUDA mixed precision, the frozen ED BPE tokenizer and `gold_wi.zip` from
`/mnt/c/Users/Ali/Downloads/fau-english-dataset/`.

The ED BPE adapter remains byte-identical to its pre-evaluation freeze
(SHA-256 `fcf244d112f55fc7e30edde4eaaabda70d282ea193b7834acbdcdac6cbc4c4ea`).
No tokenizer selection or fitting used these recognition results.

### Independent best validation metrics

| WI fold-0 method | Best CER (%) | CER epoch | Best WER (%) | WER epoch |
| --- | --- | --- | --- | --- |
| Character | 13.77171782 | 276 | 42.30576441 | 285 |
| Handwriting bigram | 16.42117744 | 264 | 44.83709273 | 265 |
| Handwriting BPE | 17.17816590 | 248 | 44.73684211 | 257 |
| Original TVA linguistic bigram | 20.93118701 | 250 | 52.43107769 | 258 |

Epochs are zero-based saved indices. BPE's best CER is
0.17178165899037803, first recorded at epoch 248; best WER is
0.4473684210526316 at epoch 257. WER at the saved best-CER epoch is
45.11278195%. Unlike BPE WD, the best-WER epoch also ties the minimum CER
(17.17816590%), so epoch 257 achieves both reported minima.

Relative to handwriting bigram WI fold 0, BPE has 0.75698846 percentage
points higher CER and 0.10025063 points lower WER. Both WD and WI fold-0
results show higher BPE CER and lower BPE WER than handwriting bigram; the
WI WER difference is only 0.10 points. Character remains lower on both metrics.
These are descriptive one-fold/one-seed comparisons, not an established
cross-fold ranking. Handwriting BPE fold 0 is now complete for WD and WI;
Unigram WD/WI is the next planned comparison.

### Saved evidence hashes

Paths are relative to `results/thesis/ed/handwriting_bpe_wi/0/`.

| File | SHA-256 |
| --- | --- |
| `train_20261008194420.yaml` | `cc5ad8c2efa032a6b6480532e4171667a8b8330d1278f4add12e50128fca287d` |
| `train_20261008194420.json` | `c8274e380950002537ba5abc0a7a3703696efc452500feaa31661f3edad7afd9` |
| `train_20261008194420.log` | `25d09a908a3d96be86e0090c9930c265bba6aec4424ef22712dc0d12ba4eb853` |
| `train_preds_20261008194420.json` | `9cef0c114f51959002efdc530acc1fada2c53cf10655b53fb4ced64fd8830151` |
| `checkpoints/best_cer.pth` | `334ba257df029a043fd3bc13caad34e026edeaf71767d43e041b5e95516a4c79` |
| `checkpoints/best_wer.pth` | `4eb407159482ac5c65530a6cffd53dd4fceac9a3877c6a9076b70a1da2c72b2e` |

## 2026-10-08 — Handwriting Unigram ED WD fold 0 completed

Verified the user's reported best values against run `20261008210048` under
`results/thesis/ed/handwriting_unigram_wd/0/`. All 300 epochs (0–299) and
prediction entries are present, with 503 WD validation labels per epoch.
The saved config exactly matches `configs/thesis/ed/unigram_handwriting_wd.yaml`
and matches the completed handwriting BPE WD model/training settings except
for tokenizer/artifact/output paths. The log confirms CUDA mixed precision,
`HandwritingUnigramTokenizer` and ED `gold_wd.zip` from
`/mnt/c/Users/Ali/Downloads/fau-english-dataset/`.

The ED Unigram adapter remains byte-identical to its pre-evaluation freeze:
SHA-256 `e1628c0d2c30cdc9d05898a848c80bfb055d282cf78d39aa27d6d1a3cf8471f0`.
Its 145 IAM pieces, learned scores and declared forced-symbol policy were
not changed after recognition evaluation.

### Independent best validation metrics

| WD fold-0 method | Best CER (%) | CER epoch | Best WER (%) | WER epoch |
| --- | --- | --- | --- | --- |
| Character | 15.83313693 | 241 | 54.64803869 | 199 |
| Handwriting bigram | 24.27056328 | 206 | 64.80386889 | 245 |
| Handwriting BPE | 24.45439547 | 185 | 63.40677055 | 261 |
| Handwriting Unigram | 24.06787650 | 265 | 63.78291241 | 229 |
| Original TVA linguistic bigram | 35.95569173 | 191 | 79.23159592 | 224 |

Epochs are zero-based saved indices. Unigram's minimum CER is
0.24067876502474664 at epoch 265 and minimum WER is
0.6378291241268136 at epoch 229. These are separate selected checkpoints.
WER at the best-CER epoch is 64.13218700%;
CER at the best-WER epoch is 24.27056328%.

Against handwriting bigram, Unigram has 0.20268678
percentage points lower CER and 1.02095648 points
lower WER. Against handwriting BPE, its CER is
0.38651897 points lower and WER is
0.37614186 points higher. Among the three
handwriting methods, Unigram has the lowest CER and BPE the lowest WER on this
fold; character has lower error on both metrics. These are one-fold/one-seed
results, not an established cross-fold ranking. Unigram WI is next, followed
by freezing and integrating the matched text-only controls discussed with the user.

### Saved evidence hashes

Paths are relative to `results/thesis/ed/handwriting_unigram_wd/0/`.

| File | SHA-256 |
| --- | --- |
| `train_20261008210048.yaml` | `bf2f97f98cd5b552db58bcf40631fa6a5370063f909f922c399f76a1e3af9ff7` |
| `train_20261008210048.json` | `982301735479486e71727b3615c9db1c5c39c16731b0d142fb9de063b4bd497e` |
| `train_20261008210048.log` | `28d878228d48f79b3c34dac489c3c2f1239789ccf67c1300c2daea8ed5da1f73` |
| `train_preds_20261008210048.json` | `4755fddb5a72822a49151f16b813e94afb864361e17ce7a049fe356f47cebce2` |
| `checkpoints/best_cer.pth` | `a73137e379214bd50ba423b98c8e16f50caf73eacc24bc6c70799861df4795bf` |
| `checkpoints/best_wer.pth` | `7579b498c555a3598954e792c6b26027461b935a1bda37ee4dd01746fa0133e8` |

## 2026-10-08 — Handwriting Unigram ED WI fold 0 completed

Verified the user's reported best values against run `20261008221323` under
`results/thesis/ed/handwriting_unigram_wi/0/`. All 300 epochs (0–299) and their
prediction entries are present, with 525 WI validation labels per epoch.
The saved YAML exactly matches `configs/thesis/ed/unigram_handwriting_wi.yaml`
and matches the completed BPE WI model/training settings except tokenizer,
artifact and output paths. The log confirms CUDA mixed precision,
`HandwritingUnigramTokenizer` and ED `gold_wi.zip` from
`/mnt/c/Users/Ali/Downloads/fau-english-dataset/`.

The Unigram adapter remains the pre-evaluation frozen artifact, SHA-256
`e1628c0d2c30cdc9d05898a848c80bfb055d282cf78d39aa27d6d1a3cf8471f0`.
No pieces, learned scores or forced-symbol policy changed after evaluation.

### Independent best WI validation metrics

| WI fold-0 method | Best CER (%) | CER epoch | Best WER (%) | WER epoch |
| --- | --- | --- | --- | --- |
| Character | 13.77171782 | 276 | 42.30576441 | 285 |
| Handwriting bigram | 16.42117744 | 264 | 44.83709273 | 265 |
| Handwriting BPE | 17.17816590 | 248 | 44.73684211 | 257 |
| Handwriting Unigram | 16.84071321 | 277 | 45.41353383 | 261 |
| Original TVA linguistic bigram | 20.93118701 | 250 | 52.43107769 | 258 |

Epochs are zero-based saved indices. Unigram's best CER is
0.16840713210816727 at epoch 277 and best WER is
0.45413533834586467 at epoch 261, from separate selected checkpoints.
WER at the best-CER epoch is 45.96491228%;
CER at the best-WER epoch is 16.95471750%.

Compared with handwriting bigram WI, Unigram CER is
0.41953577 percentage points higher and WER is
0.57644110 points higher. Compared with handwriting
BPE WI, Unigram CER is 0.33745269 points lower
and WER is 0.67669173 points higher.

### Complete current fold-0 comparison

| Method | WD CER (%) | WD WER (%) | WI CER (%) | WI WER (%) |
| --- | --- | --- | --- | --- |
| Character | 15.83313693 | 54.64803869 | 13.77171782 | 42.30576441 |
| Handwriting bigram | 24.27056328 | 64.80386889 | 16.42117744 | 44.83709273 |
| Handwriting BPE | 24.45439547 | 63.40677055 | 17.17816590 | 44.73684211 |
| Handwriting Unigram | 24.06787650 | 63.78291241 | 16.84071321 | 45.41353383 |
| Original TVA linguistic bigram | 35.95569173 | 79.23159592 | 20.93118701 | 52.43107769 |

Character has the lowest CER and WER in both distributions among these current
conditions. Among handwriting methods, Unigram has lowest WD CER, bigram has
lowest WI CER, and BPE has lowest WER in both. These are independent minima
on one fold and one seed, not a cross-fold or statistical ranking. Original TVA
linguistic bigram is an existing implementation baseline; it is not the matched
text-only BPE/Unigram control discussed with the user. All four new handwriting
BPE/Unigram WD/WI fold-0 runs are complete. Next planned work is to freeze and
integrate the IAM text-only BPE/Unigram controls for the matched comparison.

### Saved evidence hashes

Paths are relative to `results/thesis/ed/handwriting_unigram_wi/0/`.

| File | SHA-256 |
| --- | --- |
| `train_20261008221323.yaml` | `b844cb38dc2847fb15a31f40b0c39338836e7223b3f2506abce83d1e28f7a9ea` |
| `train_20261008221323.json` | `163bf0ffb94a823fa63f6f4e90bc9eba9241cc4af224ffee1cceffaa20d3292a` |
| `train_20261008221323.log` | `eba1613c8c95359cb1666b46f422e9df0f35bd4ef6f0f8f31b562f22acfcaeef` |
| `train_preds_20261008221323.json` | `d02fb41fbda62e33ec248eeb07a0cecabc056ef413a179f58ffad9172a25eff8` |
| `checkpoints/best_cer.pth` | `5a6f503afced4f4ef6974ce28a529eb6502e4df1efa8f117abaa84e64f7a27e2` |
| `checkpoints/best_wer.pth` | `e35eaded1f414b56ecead62f3697d7d692c56dc747f5c7f7469bc35ce5913016` |


## 2026-10-10 — Tokenizer artifact directories organized

Current ED handwriting vocabularies and their bundled IAM sources are now under
`artifacts/tokenizers/ed/handwriting/`; the original TVA IAM linguistic bigram
and its supporting reports are under `artifacts/tokenizers/ed/linguistic/`.
Historical custom ED and OnHW vocabularies are retained under
`artifacts/tokenizers/archive/`. See `artifacts/tokenizers/README.md` for the index.

All 17 frozen artifact files were moved without changing their bytes or hashes.
Active configurations, preparation notebooks, and audit defaults use the new
paths. The tokenizer resolver supports previous repository paths recorded in
saved recognition configurations. Historical experiment entries and frozen
reports retain their original paths. Recognition results and running character
baseline outputs are not moved; no recognition training is launched.

Validation: the CPU unittest suite ran 71 tests (64 passed, 7 optional skips).
Saved-path regression checks load every tokenizer condition with identical
encodings, and unrelated missing files still fail. All ED preparation notebook
code cells reproduced their existing files at the new locations; all 17
artifact hashes remained unchanged. Artifact index links were checked.


## 2026-10-10 — Handwriting tokenizer training moved into TVA

DTLR now supplies a compact, authenticated IAM training connectivity export.
TVA owns the selection/fitting algorithms and the current ED tokenizer training
APIs. `GreedyHandwritingBigramTokenizer.train()` selects from aggregate scores;
`HandwritingBPETokenizer.train()` collects eligible spans and learns supported
ordered merges; `HandwritingUnigramTokenizer.train()` collects candidates,
initializes from connected counts, and runs exact EM/removal-loss pruning.
The original DTLR algorithms, thresholds, length cap, 145-piece budget,
deterministic ordering, EM settings, and greedy/BPE/Viterbi ED inference policies
are preserved. Shared text-only trainer functions moved with this code, but
matched text-only ED artifacts/configs are not added by this migration.

The evidence input is `artifacts/evidence/iam/iam_connectivity_v1.json.gz`:
5,694 IAM train transcriptions, 160,536 non-whitespace pair observations, and
1,259 aggregate score rows. It retains exact usable component IDs and explicit
abstentions, without detector boxes/images or vocabulary selection. Compressed
SHA-256: `815304d2591bc187a2eea7dd76593499905c11645c8b9a146e7f1699c0e636fa`;
decompressed SHA-256:
`1b44fddd0fa76dbb4ed14517f4361c522a4415139d16307b3468e14d122b8d0c`.
DTLR authenticates all five original input exports and reconstructs aggregate
scores; TVA validates bundle hashes, split/line identities, transcription
hashes, text offsets, coverage, component semantics, and aggregate agreement.

`train_ed_tokenizers.ipynb` retains the categories/imports/`.train()` structure
and supplies this evidence path to all three handwriting methods. `.train()`
now actually recomputes candidates and learned parameters. `.prepare()` names
the previous frozen IAM-to-ED projection operation; `.load()` reuses a saved
file. No ED transcription labels enter selection or fitting. No recognition
training is launched, and recognition configs/checkpoints/results are unchanged.

The current v1 training wrapper checks recomputed learned fields against the
existing frozen experiment and retains its historical release metadata only
after exact reproduction. New `.training.json` reports alongside the three
ED handwriting vocabularies record TVA implementation/evidence hashes and
reproduction checks separately from the historical DTLR provenance. Different
corpora/policies/results require a separate version rather than replacing v1.
Original `tva/tokenizers.py` remains byte-identical to the upstream initial
commit; the linguistic IAM bigram trainer still calls its original algorithm.

Validation: the complete TVA suite ran 93 tests (86 passed, 7 optional skips),
including mathematical EM/Viterbi/removal-loss checks, connectivity-dependent
selection, text-only training without image edges, input corruption/leakage
rejection, all three full public fitting APIs, and saved-config compatibility.
All three newly fitted native models and ED projections reproduce their frozen
files byte for byte, including BPE merge order, Unigram scores/training curve,
vocabulary evidence, and IDs. Every ED notebook code cell executed successfully;
all 17 pre-existing artifact checksums stayed unchanged. DTLR's 78 tests pass,
and its exporter independently regenerated identical bundle bytes without
importing TVA. DTLR's former training CLIs point to TVA; historical Python APIs
use lazy compatibility wrappers rather than duplicate trainer implementations.
Frozen DTLR inference, prior snapshots, provenance, and evidence generation
remain available. Neither repository is committed or pushed by this change.

### 2026-10-10 — Separate linguistic helpers from handwriting tokenizers

Moved authenticated IAM input preparation and `IAMBigramTokenizer` to
`tva/iam_tokenizers.py`. It still delegates vocabulary selection and text
encoding to the unchanged original `tva/tokenizers.py` implementation.
Moved the load-only historical OnHW and ED custom linguistic classes and their
frozen identities to `tva/tokenizer_compatibility.py`; saved experiment keys
and artifacts remain supported. `tva/tokenizer_factory.py` now supplies the
shared factory, artifact path resolution, and explicit character alphabet
initialization for recognition and analysis. Updated entry points, tests, ED
notebooks, and README imports. `tva/handwriting_tokenizers.py` now contains only
handwriting-aware tokenizer classes. Tokenizer files and training algorithms
are unchanged; no recognition experiments were launched.

Validation: TVA unittest suite passed (93 tests: 86 passed, 7 optional checks
skipped). Verified all 17 frozen tokenizer artifacts remain byte-identical
and `tva/tokenizers.py` matches the original TVA commit `cff221c`. Updated
Python modules and ED notebook cells parse successfully.


## 2026-10-03 — Retired custom linguistic vocabulary builders

Removed the superseded construction paths:
`build_ed_linguistic_bigram_adapter.py`, `tva/ed_linguistic_bigram.py`,
`build_linguistic_bigram_tokenizers.py`, and `tva/linguistic_bigram.py`.
New IAM linguistic vocabularies are trained with the original TVA algorithm
through `train_iam_tva_bigram_tokenizer.ipynb`.

Retained frozen custom ED/OnHW vocabularies, frequency evidence, saved configs,
results, and the small compatibility loaders in
`tva/handwriting_bigram_tokenizer.py`. Those loaders still authenticate and
encode historical artifacts with their original greedy or utility-DP policy;
they do not select vocabularies. Their pinned artifact identities now live
beside the loaders rather than importing deleted construction modules. The
analysis notebook and historical experiment configs continue to work.

Builder-only tests were retired; frozen-artifact integrity, source-provenance,
round-trip, and runtime tests remain. The IAM notebook carries its two pinned
source hashes directly and no longer imports the retired ED builder.
All frozen JSON files remained byte-identical. Existing character-baseline
changes were preserved.

Validation: 55 repository tests completed successfully (seven optional skips).
Every IAM notebook code cell was then executed successfully, reproducing the
same tokenizer, provenance, and complete ED audit files. No recognition
training was launched. For reconstruction of the retired historical policies,
the removed source is available in Git revision
`339a2f49a3538c48aa4206c988048fd38534109b`; it is no longer an active builder
entry point. No commit or push was performed.
## 2026-10-03 — Config and artifact cleanup

Removed 11 redundant config templates: the four OnHW handwriting/custom
linguistic Bigram templates, two ED custom linguistic production templates,
four ED smoke templates, and the ED timing template. Exact historical run
configs remain in their original result directories. The related OnHW
template-only tests were retired; historical tokenizer/runtime tests remain.
ED smoke checks now derive bounded in-memory settings from the active
production configs rather than retaining duplicate YAML files.

Removed nine unused artifacts: the eight custom OnHW linguistic vocabularies
for WD/WI folds 1–4 (no corresponding saved runs), and the full IAM
letter-pair count evidence used only by the retired custom builder.
Retained both completed OnHW linguistic fold-0 vocabularies and their
unchanged original checksum manifests. Those original manifests still record
all five original folds; only the completed fold-0 artifact is retained
locally. Removed tracked configs/evidence/vocabularies are recoverable from
Git revision `339a2f49a3538c48aa4206c988048fd38534109b`.

The ED custom linguistic tokenizer remains for completed-run analysis and
the IAM notebook's three-condition comparison. Its source hashes and selected
counts remain in its frozen metadata. The IAM-only handwriting source,
ED handwriting adapter, native original-TVA tokenizer, provenance, audit,
and historical IAM+READ handwriting artifact are also retained. All retained
artifact bytes and every saved result YAML remained unchanged.

The six active ED production configs now cover character, handwriting, and
original TVA-on-IAM, each in WD/WI. Added explicitly named
`bigram_tva_original_wd.yaml` and `bigram_tva_original_wi.yaml`, with
`tokenizer: bigram`, the shared native IAM artifact, batch 32, and isolated
`results/thesis/ed/tva_original_wd|wi` directories. The two current
handwriting templates now specify batch 32, matching the actual completed ED
study and character configs. Saved historical batch settings were not edited.

The matrix launcher uses `tva_original_wd|wi` instead of the removed custom
linguistic config names. Existing output protection is preserved. Include
fold 0 explicitly when starting the new baseline; launcher defaults still
start at fold 1. Recognition training remains manual.

Validation: 52 repository tests completed successfully, with seven optional
external-data/reference skips. The original IAM notebook passed end to end against the available ED archives,
reproducing the frozen outputs. The launcher dry run validated all ten new
WD/WI fold configurations without launching recognition training. No
recognition training, commit, or push was performed.
## 2026-10-03 — Fold-0 original-TVA linguistic comparison prepared

The next comparison uses original TVA-on-IAM linguistic Bigram against the
completed IAM handwriting Bigram condition on ED fold 0. Both WD and WI
linguistic configs passed launcher preflight without launching recognition
training. The native tokenizer is already frozen; the new recognition models
have no saved runs yet.

Existing handwriting run JSON files report independently best validation
CER/WER: WD 24.270563% / 64.803869% (epochs 206 / 245), and
WI 16.421177% / 44.837093% (epochs 264 / 265). Saved run YAMLs confirm the
batch-32, seed-42, 300-epoch, seven-channel BLConv-B + BiLSTM-B protocol with
augmentation and no concatenation. Their historical dataset/tokenizer names
predate the documented ED metadata rename; those records were left unchanged.
The existing handwriting results can be reused for this matched comparison.

Manual WSL command after setting `TVA_ED_DATASET_DIR`:

```bash
/home/artellisys/miniconda3/envs/tva/bin/python run_ed_matrix.py --conditions tva_original_wd tva_original_wi --folds 0
```

Run from `/home/artellisys/TVA`. The launcher trains the two new recognizers
sequentially and evaluates validation data each epoch. It uses isolated
`tva_original_wd/0` and `tva_original_wi/0` result directories and refuses
occupied outputs. Do not use the earlier custom linguistic result directories
for this condition. Original-TVA CER/WER remain pending the manual runs.

