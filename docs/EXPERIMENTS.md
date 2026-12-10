# Thesis Experiment Log

This file records scientific runs and important development experiments. All
reported values must be traceable to the saved configuration, log, metrics,
predictions, code version, and experiment backup.

## Current ED results — frozen method (updated 2026-11-03)

This overview contains reusable results for the construction frozen in D024
and D025. Empty metric cells mean the required run is not completed locally.
Previous handwriting results, the retired Unigram EM experiment, and older
BPE/Unigram compression controls remain in the chronological entries below;
their scores are not used to fill the new `v3` cells.

**Metric rule:** every CER and WER is a percentage from the **same epoch**,
selected by lowest validation CER (earliest epoch for a tie). This follows the
new ablation plan and `tva.ed_analysis.saved_scores`. Historical entries that
report independently best WER remain unchanged; their WER can therefore differ
from this overview. Every populated CER links to its source metric file,
with the matching saved config beside it under the same run ID. Only complete
300-epoch runs are included (seed 42, batch size 32).

### 1. Character baseline — all five folds

Use the complete `character_{wd,wi}_cv_rerun` series consistently. The earlier
separate fold-0 runs remain historical results and are not mixed into these
five-fold averages. The character tokenizer has 79 output classes. Standard
deviation below is the population standard deviation across the five folds
(`ddof=0`); averages are unweighted fold means.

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

### 2. Linguistic versus handwriting-aware tokenizers — fold 0

Every condition below has 145 learned pieces and 224 output classes. The
**letters-only bigram is the primary linguistic partner** specified by D024;
original TVA bigram is retained as an additional reference. Linguistic BPE
uses the unchanged `_v2` runs. Linguistic Unigram WD/WI and all six
handwriting `v3` runs are complete. Bigram segmentation is greedy on both
sides.

Configs: [subword_comparison/](../configs/thesis/ed/subword_comparison/) and
[letters_only/](../configs/thesis/ed/letters_only/).

| Tokenizer | Setting | Linguistic CER (%) | Linguistic WER (%) | Handwriting v3 CER (%) | Handwriting v3 WER (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| Bigram (original reference) | WD | [35.9557](../results/thesis/ed/tva_original_wd/0/train_20261003230725.json) | 79.7958 | [26.0665](../results/thesis/ed/handwriting_bigram_v3_wd/0/train_20261102000404.json) | 66.8726 |
| Bigram (original reference) | WI | [20.9312](../results/thesis/ed/tva_original_wi/0/train_20261004001614.json) | 52.6316 | [16.8772](../results/thesis/ed/handwriting_bigram_v3_wi/0/train_20261102011808.json) | 45.7644 |
| Bigram (letters-only primary) | WD | [31.9444](../results/thesis/ed/linguistic_bigram_letters_wd/0/train_20261026201847.json) | 71.8968 | [26.0665](../results/thesis/ed/handwriting_bigram_v3_wd/0/train_20261102000404.json) | 66.8726 |
| Bigram (letters-only primary) | WI | [18.0218](../results/thesis/ed/linguistic_bigram_letters_wi/0/train_20261027151924.json) | 46.5664 | [16.8772](../results/thesis/ed/handwriting_bigram_v3_wi/0/train_20261102011808.json) | 45.7644 |
| BPE | WD | [27.9095](../results/thesis/ed/linguistic_bpe_v2_wd/0/train_20261026092230.json) | 68.1085 | [25.4160](../results/thesis/ed/handwriting_bpe_v3_wd/0/train_20261102023305.json) | 65.0457 |
| BPE | WI | [17.0961](../results/thesis/ed/linguistic_bpe_v2_wi/0/train_20261026103942.json) | 43.5338 | [16.7632](../results/thesis/ed/handwriting_bpe_v3_wi/0/train_20261102034657.json) | 44.1604 |
| Unigram | WD | [29.5310](../results/thesis/ed/linguistic_unigram_v2_wd/0/train_20261101184618.json) | 69.5594 | [23.8699](../results/thesis/ed/handwriting_unigram_v3_wd/0/train_20261102050157.json) | 65.1531 |
| Unigram | WI | [18.4140](../results/thesis/ed/linguistic_unigram_v2_wi/0/train_20261101200726.json) | 45.5890 | [15.3313](../results/thesis/ed/handwriting_unigram_v3_wi/0/train_20261102061619.json) | 43.0576 |

### 3. Letters-only bigram comparison — fold 0

This view shows the original text-only reference, the letters-only text-only
control, and the handwriting partner together. All have 145 bigrams and 224
output classes. Letters-only excludes space-, digit- and punctuation-containing
bigrams; those characters remain individual tokens in recognition targets.
The completed letters-only runs are reused. The handwriting columns use
the completed `bigram_v3` runs, separately from previous handwriting scores.

| Setting | Original linguistic CER (%) | Original linguistic WER (%) | Letters-only linguistic CER (%) | Letters-only linguistic WER (%) | Handwriting v3 CER (%) | Handwriting v3 WER (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WD | [35.9557](../results/thesis/ed/tva_original_wd/0/train_20261003230725.json) | 79.7958 | [31.9444](../results/thesis/ed/linguistic_bigram_letters_wd/0/train_20261026201847.json) | 71.8968 | [26.0665](../results/thesis/ed/handwriting_bigram_v3_wd/0/train_20261102000404.json) | 66.8726 |
| WI | [20.9312](../results/thesis/ed/tva_original_wi/0/train_20261004001614.json) | 52.6316 | [18.0218](../results/thesis/ed/linguistic_bigram_letters_wi/0/train_20261027151924.json) | 46.5664 | [16.8772](../results/thesis/ed/handwriting_bigram_v3_wi/0/train_20261102011808.json) | 45.7644 |

### 4. Compression-matched comparison — fold 0

Vocabulary size is chosen using IAM training text to approximately match
each handwriting `v3` partner's characters per token. The current linguistic
controls have **62 bigrams / 141 classes**, **71 BPE pieces / 150 classes**,
and **36 Unigram pieces / 115 classes**; handwriting partners have 145 pieces
and 224 classes. Both sides use TVA's trainers. The existing matched bigram
runs are reusable. Previous 59-merge BPE and 55-piece Unigram EM results do
not fill the new BPE/Unigram cells.

Configs: [compression_matched/](../configs/thesis/ed/compression_matched/).
Matching is approximate on IAM, not guaranteed on ED; class counts also
differ, so this comparison does not isolate compression alone.

| Tokenizer | Setting | Linguistic pieces / classes | Matched linguistic CER (%) | Matched linguistic WER (%) | Handwriting v3 CER (%) | Handwriting v3 WER (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Bigram | WD | 62 / 141 | [22.8848](../results/thesis/ed/linguistic_bigram_matched_v2_wd/0/train_20261031163351.json) | 64.4277 | [26.0665](../results/thesis/ed/handwriting_bigram_v3_wd/0/train_20261102000404.json) | 66.8726 |
| Bigram | WI | 62 / 141 | [17.1736](../results/thesis/ed/linguistic_bigram_matched_v2_wi/0/train_20261031224705.json) | 46.1905 | [16.8772](../results/thesis/ed/handwriting_bigram_v3_wi/0/train_20261102011808.json) | 45.7644 |
| BPE | WD | 71 / 150 | [24.3884](../results/thesis/ed/linguistic_bpe_matched_v3_wd/0/train_20261102151215.json) | 64.6964 | [25.4160](../results/thesis/ed/handwriting_bpe_v3_wd/0/train_20261102023305.json) | 65.0457 |
| BPE | WI | 71 / 150 | [16.5990](../results/thesis/ed/linguistic_bpe_matched_v3_wi/0/train_20261102162636.json) | 44.7619 | [16.7632](../results/thesis/ed/handwriting_bpe_v3_wi/0/train_20261102034657.json) | 44.1604 |
| Unigram | WD | 36 / 115 | [21.0747](../results/thesis/ed/linguistic_unigram_matched_v3_wd/0/train_20261102174155.json) | 61.2305 | [23.8699](../results/thesis/ed/handwriting_unigram_v3_wd/0/train_20261102050157.json) | 65.1531 |
| Unigram | WI | 36 / 115 | [15.6870](../results/thesis/ed/linguistic_unigram_matched_v3_wi/0/train_20261102185535.json) | 44.1103 | [15.3313](../results/thesis/ed/handwriting_unigram_v3_wi/0/train_20261102061619.json) | 43.0576 |

All six compression-matched WD/WI conditions are complete. The handwriting
columns reuse the same six completed `v3` runs; the new BPE/Unigram scores
use `v3` controls.

### 5. Size-and-compression-matched bigram draws — fold 0

Each frequency-weighted draw and the handwriting partner have 145 letter
bigrams and 224 classes, with greedy segmentation. Draws use the same 389
eligible IAM pairs (at least 20 aligned observations), selecting by text
frequency without connectivity-rate ranking. Their IAM compression is within
0.001 characters per token of the handwriting partner, 1.335293. Draws 0, 1
and 2 use vocabulary-drawing seeds 2, 3 and 4; the recognition seed is **42
for every run**. These are three vocabularies, not three recognition seeds
or three folds.

Configs: [size_and_compression_matched/](../configs/thesis/ed/size_and_compression_matched/).
The same WD/WI handwriting `bigram_v3` scores are repeated for comparison,
not counted as new recognition runs. All six draw runs are complete.

| Draw | Setting | Drawn linguistic CER (%) | Drawn linguistic WER (%) | Handwriting v3 CER (%) | Handwriting v3 WER (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | WD | [26.8489](../results/thesis/ed/linguistic_bigram_drawn0_wd/0/train_20261103092340.json) | 68.5116 | [26.0665](../results/thesis/ed/handwriting_bigram_v3_wd/0/train_20261102000404.json) | 66.8726 |
| 0 | WI | [17.8804](../results/thesis/ed/linguistic_bigram_drawn0_wi/0/train_20261103103617.json) | 47.7694 | [16.8772](../results/thesis/ed/handwriting_bigram_v3_wi/0/train_20261102011808.json) | 45.7644 |
| 1 | WD | [26.4153](../results/thesis/ed/linguistic_bigram_drawn1_wd/0/train_20261103115048.json) | 67.1413 | [26.0665](../results/thesis/ed/handwriting_bigram_v3_wd/0/train_20261102000404.json) | 66.8726 |
| 1 | WI | [17.0414](../results/thesis/ed/linguistic_bigram_drawn1_wi/0/train_20261103130413.json) | 46.0902 | [16.8772](../results/thesis/ed/handwriting_bigram_v3_wi/0/train_20261102011808.json) | 45.7644 |
| 2 | WD | [27.2402](../results/thesis/ed/linguistic_bigram_drawn2_wd/0/train_20261103141840.json) | 67.9205 | [26.0665](../results/thesis/ed/handwriting_bigram_v3_wd/0/train_20261102000404.json) | 66.8726 |
| 2 | WI | [17.9169](../results/thesis/ed/linguistic_bigram_drawn2_wi/0/train_20261103153222.json) | 47.5439 | [16.8772](../results/thesis/ed/handwriting_bigram_v3_wi/0/train_20261102011808.json) | 45.7644 |

Handwriting has lower CER and WER in all six draw comparisons on fold 0.
This is preliminary evidence in its favor under matched vocabulary size and
approximate IAM compression, not a significance test or five-fold result.
Compression is not guaranteed identical on ED. Tables 2–5 cover fold 0 only;
the character table alone includes five-fold averages.


---

The chronological experiment log follows. Earlier results remain unchanged
and describe the tokenizer version and reporting convention used at the time.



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
| WD | Bigram | [35.96](../results/thesis/ed/tva_original_wd/0/train_20261003230725.json) | [**24.27**](../results/thesis/ed/handwriting_wd/0/train_20260923234401.json) | 79.23 | **64.80** |
| WD | BPE | [28.97](../results/thesis/ed/linguistic_bpe_wd/0/train_20261019101032.json) | [**24.45**](../results/thesis/ed/handwriting_bpe_wd/0/train_20261008183405.json) | 67.28 | **63.41** |
| WD | Unigram | [30.12](../results/thesis/ed/linguistic_unigram_wd/0/train_20261019121946.json) | [**24.07**](../results/thesis/ed/handwriting_unigram_wd/0/train_20261008210048.json) | 70.04 | **63.78** |
| WI | Bigram | [20.93](../results/thesis/ed/tva_original_wi/0/train_20261004001614.json) | [**16.42**](../results/thesis/ed/handwriting_wi/0/train_20260924144953.json) | 52.43 | **44.84** |
| WI | BPE | [18.01](../results/thesis/ed/linguistic_bpe_wi/0/train_20261019111405.json) | [**17.18**](../results/thesis/ed/handwriting_bpe_wi/0/train_20261008194420.json) | 45.21 | **44.74** |
| WI | Unigram | [18.71](../results/thesis/ed/linguistic_unigram_wi/0/train_20261019132426.json) | [**16.84**](../results/thesis/ed/handwriting_unigram_wi/0/train_20261008221323.json) | 46.59 | **45.41** |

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
| `bpe_linguistic_wd` | [subword_comparison/bpe_linguistic_wd.yaml](../configs/thesis/ed/subword_comparison/bpe_linguistic_wd.yaml) | [train_20261026092230.json](../results/thesis/ed/linguistic_bpe_v2_wd/0/train_20261026092230.json) |
| `bpe_linguistic_wi` | [subword_comparison/bpe_linguistic_wi.yaml](../configs/thesis/ed/subword_comparison/bpe_linguistic_wi.yaml) | [train_20261026103942.json](../results/thesis/ed/linguistic_bpe_v2_wi/0/train_20261026103942.json) |
| `bpe_handwriting_wd` | [subword_comparison/bpe_handwriting_wd.yaml](../configs/thesis/ed/subword_comparison/bpe_handwriting_wd.yaml) | [train_20261026120710.json](../results/thesis/ed/handwriting_bpe_v2_wd/0/train_20261026120710.json) |
| `bpe_handwriting_wi` | [subword_comparison/bpe_handwriting_wi.yaml](../configs/thesis/ed/subword_comparison/bpe_handwriting_wi.yaml) | [train_20261026131408.json](../results/thesis/ed/handwriting_bpe_v2_wi/0/train_20261026131408.json) |
| `unigram_handwriting_wd` | [subword_comparison/unigram_handwriting_wd.yaml](../configs/thesis/ed/subword_comparison/unigram_handwriting_wd.yaml) | [train_20261026152016.json](../results/thesis/ed/handwriting_unigram_v2_wd/0/train_20261026152016.json) |
| `unigram_handwriting_wi` | [subword_comparison/unigram_handwriting_wi.yaml](../configs/thesis/ed/subword_comparison/unigram_handwriting_wi.yaml) | [train_20261026163746.json](../results/thesis/ed/handwriting_unigram_v2_wi/0/train_20261026163746.json) |
| `unigram_linguistic_em_wd` | [unigram_trainer/unigram_linguistic_em_wd.yaml](../configs/thesis/ed/unigram_trainer/unigram_linguistic_em_wd.yaml) | [train_20261026175409.json](../results/thesis/ed/linguistic_unigram_em_wd/0/train_20261026175409.json) |
| `unigram_linguistic_em_wi` | [unigram_trainer/unigram_linguistic_em_wi.yaml](../configs/thesis/ed/unigram_trainer/unigram_linguistic_em_wi.yaml) | [train_20261026185955.json](../results/thesis/ed/linguistic_unigram_em_wi/0/train_20261026185955.json) |
| `bigram_linguistic_letters_wd` | [letters_only/bigram_linguistic_letters_wd.yaml](../configs/thesis/ed/letters_only/bigram_linguistic_letters_wd.yaml) | [train_20261026201847.json](../results/thesis/ed/linguistic_bigram_letters_wd/0/train_20261026201847.json) |
| `bigram_linguistic_letters_wi` | [letters_only/bigram_linguistic_letters_wi.yaml](../configs/thesis/ed/letters_only/bigram_linguistic_letters_wi.yaml) | [train_20261027151924.json](../results/thesis/ed/linguistic_bigram_letters_wi/0/train_20261027151924.json) |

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
[WD](../results/thesis/ed/handwriting_wd/0/train_20260923234401.json) and
[WI](../results/thesis/ed/handwriting_wi/0/train_20260924144953.json).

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
  [`subword_comparison/unigram_linguistic_wd.yaml`](../configs/thesis/ed/subword_comparison/unigram_linguistic_wd.yaml)
  and [`subword_comparison/unigram_linguistic_wi.yaml`](../configs/thesis/ed/subword_comparison/unigram_linguistic_wi.yaml).
  Their configured `linguistic_unigram_v2_{wd,wi}/0/` directories contain no
  local metric summaries at recording time. The supplied EM pair completes the
  separate trainer-control comparison; it does not fill these two conditions.
- No new bigram-pair or character runs are required for these unchanged
  tokenizers. Both letters-only runs and both EM runs have all four reported
  metrics, so nothing is missing within those supplied conditions.
- Compression-matched recognition scores were not supplied in this message
  and are outside this entry.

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
records: [bigram](../artifacts/tokenizers/ed/linguistic/bigram_matched/selection.json),
[BPE](../artifacts/tokenizers/ed/linguistic/bpe_matched/selection.json), and
[Unigram](../artifacts/tokenizers/ed/linguistic/unigram_matched/selection.json).

### Commands and saved runs

Run commands use `python main.py -c <config>`, from the repository root.
Metric links below include each configured output directory and fold.

| Condition | Config | Saved metrics |
| --- | --- | --- |
| `bigram_linguistic_matched_wd` | [compression_matched/bigram_linguistic_matched_wd.yaml](../configs/thesis/ed/compression_matched/bigram_linguistic_matched_wd.yaml) | [train_20261031163351.json](../results/thesis/ed/linguistic_bigram_matched_v2_wd/0/train_20261031163351.json) |
| `bigram_linguistic_matched_wi` | [compression_matched/bigram_linguistic_matched_wi.yaml](../configs/thesis/ed/compression_matched/bigram_linguistic_matched_wi.yaml) | [train_20261031224705.json](../results/thesis/ed/linguistic_bigram_matched_v2_wi/0/train_20261031224705.json) |
| `bpe_linguistic_matched_wd` | [compression_matched/bpe_linguistic_matched_wd.yaml](../configs/thesis/ed/compression_matched/bpe_linguistic_matched_wd.yaml) | [train_20261101001738.json](../results/thesis/ed/linguistic_bpe_matched_v2_wd/0/train_20261101001738.json) |
| `bpe_linguistic_matched_wi` | [compression_matched/bpe_linguistic_matched_wi.yaml](../configs/thesis/ed/compression_matched/bpe_linguistic_matched_wi.yaml) | [train_20261101123121.json](../results/thesis/ed/linguistic_bpe_matched_v2_wi/0/train_20261101123121.json) |
| `unigram_linguistic_matched_wd` | [compression_matched/unigram_linguistic_matched_wd.yaml](../configs/thesis/ed/compression_matched/unigram_linguistic_matched_wd.yaml) | [train_20261101135333.json](../results/thesis/ed/linguistic_unigram_matched_wd/0/train_20261101135333.json) |
| `unigram_linguistic_matched_wi` | [compression_matched/unigram_linguistic_matched_wi.yaml](../configs/thesis/ed/compression_matched/unigram_linguistic_matched_wi.yaml) | [train_20261101151209.json](../results/thesis/ed/linguistic_unigram_matched_wi/0/train_20261101151209.json) |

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

- Bigram: [WD](../results/thesis/ed/handwriting_wd/0/train_20260923234401.json), [WI](../results/thesis/ed/handwriting_wi/0/train_20260924144953.json).
- Bpe: [WD](../results/thesis/ed/handwriting_bpe_v2_wd/0/train_20261026120710.json), [WI](../results/thesis/ed/handwriting_bpe_v2_wi/0/train_20261026131408.json).
- Unigram: [WD](../results/thesis/ed/handwriting_unigram_v2_wd/0/train_20261026152016.json), [WI](../results/thesis/ed/handwriting_unigram_v2_wi/0/train_20261026163746.json).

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
| WD | 166 | [29.5310](../results/thesis/ed/linguistic_unigram_v2_wd/0/train_20261101184618.json) | 69.5594 | 12.455268389662027 | 42.17693836978131 |
| WI | 276 | [18.4140](../results/thesis/ed/linguistic_unigram_v2_wi/0/train_20261101200726.json) | 45.5890 | 7.691428571428571 | 41.76952380952381 |

### Commands and saved evidence

Commands are `python main.py -c <config>` from the repository root.

| Setting | Launch config | Saved config | Saved metrics |
| --- | --- | --- | --- |
| WD | [unigram_linguistic_wd.yaml](../configs/thesis/ed/subword_comparison/unigram_linguistic_wd.yaml) | [train_20261101184618.yaml](../results/thesis/ed/linguistic_unigram_v2_wd/0/train_20261101184618.yaml) | [train_20261101184618.json](../results/thesis/ed/linguistic_unigram_v2_wd/0/train_20261101184618.json) |
| WI | [unigram_linguistic_wi.yaml](../configs/thesis/ed/subword_comparison/unigram_linguistic_wi.yaml) | [train_20261101200726.yaml](../results/thesis/ed/linguistic_unigram_v2_wi/0/train_20261101200726.yaml) | [train_20261101200726.json](../results/thesis/ed/linguistic_unigram_v2_wi/0/train_20261101200726.json) |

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

- [train_20261101184618.json](../results/thesis/ed/linguistic_unigram_v2_wd/0/train_20261101184618.json): SHA-256 `4322e5dc6848bc353acac7314c465c36f5199b1e88d054f26d64d3c1cdbc0b02`.
- [train_20261101184618.yaml](../results/thesis/ed/linguistic_unigram_v2_wd/0/train_20261101184618.yaml): SHA-256 `98eafa9c241dc05c8da92415d1935f6961146782da4b2b90ac8eb960eb217ba0`.
- [0.json](../artifacts/tokenizers/ed/linguistic/unigram/0.json): SHA-256 `3f2b8cc923f100eec2bf6d3d1d882e8120e8607a2eb579a12069cc49d526c75c`.

**WI:**

- [train_20261101200726.json](../results/thesis/ed/linguistic_unigram_v2_wi/0/train_20261101200726.json): SHA-256 `345e29453c7ace3563b6fecf982ad4dfa5648be2cfb064e919b7952c274a07c0`.
- [train_20261101200726.yaml](../results/thesis/ed/linguistic_unigram_v2_wi/0/train_20261101200726.yaml): SHA-256 `324a73e56ef0ca3fa4433cd11b9b69a9efcd80d2de6c83065f7b9dcdb8af7f85`.
- [0.json](../artifacts/tokenizers/ed/linguistic/unigram/0.json): SHA-256 `3f2b8cc923f100eec2bf6d3d1d882e8120e8607a2eb579a12069cc49d526c75c`.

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
| Bigram | WD | 273 | [26.0665](../results/thesis/ed/handwriting_bigram_v3_wd/0/train_20261102000404.json) | 66.8726 | 10.99403578528827 |
| Bigram | WI | 277 | [16.8772](../results/thesis/ed/handwriting_bigram_v3_wi/0/train_20261102011808.json) | 45.7644 | 7.0495238095238095 |
| BPE | WD | 188 | [25.4160](../results/thesis/ed/handwriting_bpe_v3_wd/0/train_20261102023305.json) | 65.0457 | 10.719681908548708 |
| BPE | WI | 273 | [16.7632](../results/thesis/ed/handwriting_bpe_v3_wi/0/train_20261102034657.json) | 44.1604 | 7.001904761904762 |
| Unigram | WD | 142 | [23.8699](../results/thesis/ed/handwriting_unigram_v3_wd/0/train_20261102050157.json) | 65.1531 | 10.067594433399602 |
| Unigram | WI | 284 | [15.3313](../results/thesis/ed/handwriting_unigram_v3_wi/0/train_20261102061619.json) | 43.0576 | 6.403809523809524 |

Average sentence length is 42.17693836978131 for WD and 41.76952380952381
for WI. These are fold-0, single-seed results, not five-fold averages.

### Commands and saved evidence

Commands use `python main.py -c <config>` from the repository root.

| Tokenizer | Setting | Launch config | Saved config | Saved metrics |
| --- | --- | --- | --- | --- |
| Bigram | WD | [bigram_handwriting_wd.yaml](../configs/thesis/ed/subword_comparison/bigram_handwriting_wd.yaml) | [train_20261102000404.yaml](../results/thesis/ed/handwriting_bigram_v3_wd/0/train_20261102000404.yaml) | [train_20261102000404.json](../results/thesis/ed/handwriting_bigram_v3_wd/0/train_20261102000404.json) |
| Bigram | WI | [bigram_handwriting_wi.yaml](../configs/thesis/ed/subword_comparison/bigram_handwriting_wi.yaml) | [train_20261102011808.yaml](../results/thesis/ed/handwriting_bigram_v3_wi/0/train_20261102011808.yaml) | [train_20261102011808.json](../results/thesis/ed/handwriting_bigram_v3_wi/0/train_20261102011808.json) |
| BPE | WD | [bpe_handwriting_wd.yaml](../configs/thesis/ed/subword_comparison/bpe_handwriting_wd.yaml) | [train_20261102023305.yaml](../results/thesis/ed/handwriting_bpe_v3_wd/0/train_20261102023305.yaml) | [train_20261102023305.json](../results/thesis/ed/handwriting_bpe_v3_wd/0/train_20261102023305.json) |
| BPE | WI | [bpe_handwriting_wi.yaml](../configs/thesis/ed/subword_comparison/bpe_handwriting_wi.yaml) | [train_20261102034657.yaml](../results/thesis/ed/handwriting_bpe_v3_wi/0/train_20261102034657.yaml) | [train_20261102034657.json](../results/thesis/ed/handwriting_bpe_v3_wi/0/train_20261102034657.json) |
| Unigram | WD | [unigram_handwriting_wd.yaml](../configs/thesis/ed/subword_comparison/unigram_handwriting_wd.yaml) | [train_20261102050157.yaml](../results/thesis/ed/handwriting_unigram_v3_wd/0/train_20261102050157.yaml) | [train_20261102050157.json](../results/thesis/ed/handwriting_unigram_v3_wd/0/train_20261102050157.json) |
| Unigram | WI | [unigram_handwriting_wi.yaml](../configs/thesis/ed/subword_comparison/unigram_handwriting_wi.yaml) | [train_20261102061619.yaml](../results/thesis/ed/handwriting_unigram_v3_wi/0/train_20261102061619.yaml) | [train_20261102061619.json](../results/thesis/ed/handwriting_unigram_v3_wi/0/train_20261102061619.json) |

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

- [train_20261102000404.json](../results/thesis/ed/handwriting_bigram_v3_wd/0/train_20261102000404.json): SHA-256 `621a1c149ff3f56e23f414cd709f39bc2bb38fe6d316f0ff97da2c97fd814e33`.
- [train_20261102000404.yaml](../results/thesis/ed/handwriting_bigram_v3_wd/0/train_20261102000404.yaml): SHA-256 `81f5aa14f62f363f23bc8c54471626749aec2ca5de0649f1a990f9879a8ae528`.
- [0.json](../artifacts/tokenizers/ed/handwriting/bigram_v3/0.json): SHA-256 `d95208440c44505beaada1f29aee253fd8348bc8c77c16fd1b21d90b8e7743a7`.
- [0.scores.json](../artifacts/tokenizers/ed/handwriting/bigram_v3/0.scores.json): SHA-256 `83b45f93c396febf9f00532b6729469e560d3523a8a82942e27e18104b8fff15`.

**Bigram WI:**

- [train_20261102011808.json](../results/thesis/ed/handwriting_bigram_v3_wi/0/train_20261102011808.json): SHA-256 `f3b291ca8efc7413bdbf20bf95b52874cda713a00d34ed55d1d55ac1e4326e2a`.
- [train_20261102011808.yaml](../results/thesis/ed/handwriting_bigram_v3_wi/0/train_20261102011808.yaml): SHA-256 `5facbfb8216c34aea6bf99d1fac32029ae975804feaf2e58c4b6567d7f104d29`.
- [0.json](../artifacts/tokenizers/ed/handwriting/bigram_v3/0.json): SHA-256 `d95208440c44505beaada1f29aee253fd8348bc8c77c16fd1b21d90b8e7743a7`.
- [0.scores.json](../artifacts/tokenizers/ed/handwriting/bigram_v3/0.scores.json): SHA-256 `83b45f93c396febf9f00532b6729469e560d3523a8a82942e27e18104b8fff15`.

**BPE WD:**

- [train_20261102023305.json](../results/thesis/ed/handwriting_bpe_v3_wd/0/train_20261102023305.json): SHA-256 `75ddeed36d2bd4d64f1a01fcc15fe18bfa8a533fc9884ae55f1d0fdf8fee7f35`.
- [train_20261102023305.yaml](../results/thesis/ed/handwriting_bpe_v3_wd/0/train_20261102023305.yaml): SHA-256 `f785554c02a0fbb9453f017b0c66afb03e48e50d6e74e6991e66914a66e65086`.
- [0.json](../artifacts/tokenizers/ed/handwriting/bpe_v3/0.json): SHA-256 `c20e029e3ab8d8be7f67e58aa8816a3c2930ade9ef6356dfe4d65bd68bf1f3fc`.

**BPE WI:**

- [train_20261102034657.json](../results/thesis/ed/handwriting_bpe_v3_wi/0/train_20261102034657.json): SHA-256 `c3bfe440ad641db563fac21e2dee954c396ceaa3a4aeded892d5b0afe5235511`.
- [train_20261102034657.yaml](../results/thesis/ed/handwriting_bpe_v3_wi/0/train_20261102034657.yaml): SHA-256 `c35e368eba737088ac29e417feaafb87421964798e254a12b95b8cfed6aaa8c6`.
- [0.json](../artifacts/tokenizers/ed/handwriting/bpe_v3/0.json): SHA-256 `c20e029e3ab8d8be7f67e58aa8816a3c2930ade9ef6356dfe4d65bd68bf1f3fc`.

**Unigram WD:**

- [train_20261102050157.json](../results/thesis/ed/handwriting_unigram_v3_wd/0/train_20261102050157.json): SHA-256 `516f8d3dcb64c96254718ae2310e2e0c4d1cfd3977031a6413e1fd8c7bad6d53`.
- [train_20261102050157.yaml](../results/thesis/ed/handwriting_unigram_v3_wd/0/train_20261102050157.yaml): SHA-256 `c193e511a2f38f53b8b2786fbf5e49f158a8f30f004d31fe78bd7ff1f6a6eceb`.
- [0.json](../artifacts/tokenizers/ed/handwriting/unigram_v3/0.json): SHA-256 `e9887467132cf55674b1145213a5d66de51c23b5ca61099bb1cc1419525a6e5d`.

**Unigram WI:**

- [train_20261102061619.json](../results/thesis/ed/handwriting_unigram_v3_wi/0/train_20261102061619.json): SHA-256 `9d24835f58a1644926a4a02f69ccf119c82768074f640046497e936b9d5996b1`.
- [train_20261102061619.yaml](../results/thesis/ed/handwriting_unigram_v3_wi/0/train_20261102061619.yaml): SHA-256 `bff91ec5e6d7cc9aee31c9e77859b07f616e4a65e22a83a1ef6d46d62c4f76ee`.
- [0.json](../artifacts/tokenizers/ed/handwriting/unigram_v3/0.json): SHA-256 `e9887467132cf55674b1145213a5d66de51c23b5ca61099bb1cc1419525a6e5d`.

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
| BPE | WD | 161 | [24.3884](../results/thesis/ed/linguistic_bpe_matched_v3_wd/0/train_20261102151215.json) | 64.6964 | 10.286282306163022 |
| BPE | WI | 276 | [16.5990](../results/thesis/ed/linguistic_bpe_matched_v3_wi/0/train_20261102162636.json) | 44.7619 | 6.933333333333334 |
| Unigram | WD | 265 | [21.0747](../results/thesis/ed/linguistic_unigram_matched_v3_wd/0/train_20261102174155.json) | 61.2305 | 8.888667992047713 |
| Unigram | WI | 242 | [15.6870](../results/thesis/ed/linguistic_unigram_matched_v3_wi/0/train_20261102185535.json) | 44.1103 | 6.552380952380952 |

Average sentence length is 42.17693836978131 for WD and 41.76952380952381
for WI. These are fold-0, single-seed results, not five-fold averages.

### Commands and saved evidence

Commands use `python main.py -c <config>` from the repository root.

| Tokenizer | Setting | Launch config | Saved config | Saved metrics |
| --- | --- | --- | --- | --- |
| BPE | WD | [bpe_linguistic_matched_wd.yaml](../configs/thesis/ed/compression_matched/bpe_linguistic_matched_wd.yaml) | [train_20261102151215.yaml](../results/thesis/ed/linguistic_bpe_matched_v3_wd/0/train_20261102151215.yaml) | [train_20261102151215.json](../results/thesis/ed/linguistic_bpe_matched_v3_wd/0/train_20261102151215.json) |
| BPE | WI | [bpe_linguistic_matched_wi.yaml](../configs/thesis/ed/compression_matched/bpe_linguistic_matched_wi.yaml) | [train_20261102162636.yaml](../results/thesis/ed/linguistic_bpe_matched_v3_wi/0/train_20261102162636.yaml) | [train_20261102162636.json](../results/thesis/ed/linguistic_bpe_matched_v3_wi/0/train_20261102162636.json) |
| Unigram | WD | [unigram_linguistic_matched_wd.yaml](../configs/thesis/ed/compression_matched/unigram_linguistic_matched_wd.yaml) | [train_20261102174155.yaml](../results/thesis/ed/linguistic_unigram_matched_v3_wd/0/train_20261102174155.yaml) | [train_20261102174155.json](../results/thesis/ed/linguistic_unigram_matched_v3_wd/0/train_20261102174155.json) |
| Unigram | WI | [unigram_linguistic_matched_wi.yaml](../configs/thesis/ed/compression_matched/unigram_linguistic_matched_wi.yaml) | [train_20261102185535.yaml](../results/thesis/ed/linguistic_unigram_matched_v3_wi/0/train_20261102185535.yaml) | [train_20261102185535.json](../results/thesis/ed/linguistic_unigram_matched_v3_wi/0/train_20261102185535.json) |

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
| BPE | WD | 24.3884 | [25.4160](../results/thesis/ed/handwriting_bpe_v3_wd/0/train_20261102023305.json) | 64.6964 | 65.0457 |
| BPE | WI | 16.5990 | [16.7632](../results/thesis/ed/handwriting_bpe_v3_wi/0/train_20261102034657.json) | 44.7619 | 44.1604 |
| Unigram | WD | 21.0747 | [23.8699](../results/thesis/ed/handwriting_unigram_v3_wd/0/train_20261102050157.json) | 61.2305 | 65.1531 |
| Unigram | WI | 15.6870 | [15.3313](../results/thesis/ed/handwriting_unigram_v3_wi/0/train_20261102061619.json) | 44.1103 | 43.0576 |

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

- [train_20261102151215.json](../results/thesis/ed/linguistic_bpe_matched_v3_wd/0/train_20261102151215.json): SHA-256 `f885578cbdab9b32adc43783339c47a91190465e2cfeaad527ccdda9487f3957`.
- [train_20261102151215.yaml](../results/thesis/ed/linguistic_bpe_matched_v3_wd/0/train_20261102151215.yaml): SHA-256 `d2fc0b61f105fe030980e9bac5a1792c8bf612ca588bc06145b74cf55c77eba5`.
- [0.json](../artifacts/tokenizers/ed/linguistic/bpe_matched_v3/0.json): SHA-256 `6871bda898d841db36d811a8312c75fbf25e8c7518c5dc12a6da0e5a217169a1`.
- [selection.json](../artifacts/tokenizers/ed/linguistic/bpe_matched_v3/selection.json): SHA-256 `654040b66702580464a8422ce016e18280587341d5839f7c037d7358ccdc0d52`.

**BPE WI:**

- [train_20261102162636.json](../results/thesis/ed/linguistic_bpe_matched_v3_wi/0/train_20261102162636.json): SHA-256 `2ca5446fb4938b0bc54d1ade87c8fc7f0439737a6f270a3af1411fb33b219a4d`.
- [train_20261102162636.yaml](../results/thesis/ed/linguistic_bpe_matched_v3_wi/0/train_20261102162636.yaml): SHA-256 `50409e32c6bd665733410ddc9c30aa807cf9e58d814e8b3a73699fded9578517`.
- [0.json](../artifacts/tokenizers/ed/linguistic/bpe_matched_v3/0.json): SHA-256 `6871bda898d841db36d811a8312c75fbf25e8c7518c5dc12a6da0e5a217169a1`.
- [selection.json](../artifacts/tokenizers/ed/linguistic/bpe_matched_v3/selection.json): SHA-256 `654040b66702580464a8422ce016e18280587341d5839f7c037d7358ccdc0d52`.

**Unigram WD:**

- [train_20261102174155.json](../results/thesis/ed/linguistic_unigram_matched_v3_wd/0/train_20261102174155.json): SHA-256 `18a200adcc34b32773039a18a21f203980ddc45d85345d6eea6078f614473028`.
- [train_20261102174155.yaml](../results/thesis/ed/linguistic_unigram_matched_v3_wd/0/train_20261102174155.yaml): SHA-256 `a59f7df75996b9e7757b615ff3f229bf40bdd1aa737ff17cbc926b6c5e4bde36`.
- [0.json](../artifacts/tokenizers/ed/linguistic/unigram_matched_v3/0.json): SHA-256 `f6ccbb8073ef1db3aac78140e46bdfc1e72b5aec47cbdbf30ffa58bccac6959e`.
- [selection.json](../artifacts/tokenizers/ed/linguistic/unigram_matched_v3/selection.json): SHA-256 `8c7adfa3157ccf684b33a97c4c8233e2dc5720334c11d7305b6f276b987b53d4`.

**Unigram WI:**

- [train_20261102185535.json](../results/thesis/ed/linguistic_unigram_matched_v3_wi/0/train_20261102185535.json): SHA-256 `e525a1c12f12399b87159b1ce38668eef6d266988e0e1b66105bd063cf4a9654`.
- [train_20261102185535.yaml](../results/thesis/ed/linguistic_unigram_matched_v3_wi/0/train_20261102185535.yaml): SHA-256 `bb3af64128e9151234a84fd13ed5346f2e52490f483ac72dbf8f37bc7e3d39ab`.
- [0.json](../artifacts/tokenizers/ed/linguistic/unigram_matched_v3/0.json): SHA-256 `f6ccbb8073ef1db3aac78140e46bdfc1e72b5aec47cbdbf30ffa58bccac6959e`.
- [selection.json](../artifacts/tokenizers/ed/linguistic/unigram_matched_v3/selection.json): SHA-256 `8c7adfa3157ccf684b33a97c4c8233e2dc5720334c11d7305b6f276b987b53d4`.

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
| [0](../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw0/selection.json) | 2 | 0.542 | 1.335487 | 61 |
| [1](../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw1/selection.json) | 3 | 0.466 | 1.334800 | 62 |
| [2](../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw2/selection.json) | 4 | 0.496 | 1.334568 | 60 |

The handwriting target is 1.335293 IAM characters per token; the tolerance
is 0.001. These vocabulary-drawing seeds differ from the fixed recognition
seed 42. All three draws use fold 0, so this is not a fold or training-seed
variance estimate. The [shared draw record](../artifacts/tokenizers/ed/linguistic/bigram_drawn/draws.json)
also records the rejected candidate seeds.

### Primary scores: CER and WER at the best-CER epoch

Both percentages are from the same epoch, selected by minimum validation CER
with the earliest epoch breaking ties.

| Draw | Setting | Selected epoch | CER (%) | WER (%) | Mean Levenshtein distance |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | WD | 142 | [26.8489](../results/thesis/ed/linguistic_bigram_drawn0_wd/0/train_20261103092340.json) | 68.5116 | 11.324055666003977 |
| 0 | WI | 283 | [17.8804](../results/thesis/ed/linguistic_bigram_drawn0_wi/0/train_20261103103617.json) | 47.7694 | 7.47047619047619 |
| 1 | WD | 257 | [26.4153](../results/thesis/ed/linguistic_bigram_drawn1_wd/0/train_20261103115048.json) | 67.1413 | 11.141153081510934 |
| 1 | WI | 285 | [17.0414](../results/thesis/ed/linguistic_bigram_drawn1_wi/0/train_20261103130413.json) | 46.0902 | 7.118095238095238 |
| 2 | WD | 239 | [27.2402](../results/thesis/ed/linguistic_bigram_drawn2_wd/0/train_20261103141840.json) | 67.9205 | 11.489065606361828 |
| 2 | WI | 284 | [17.9169](../results/thesis/ed/linguistic_bigram_drawn2_wi/0/train_20261103153222.json) | 47.5439 | 7.483809523809524 |

Average sentence length is 42.17693836978131 for WD and 41.76952380952381
for WI. The same-epoch handwriting comparison is in current-results table 5;
its sources are [WD](../results/thesis/ed/handwriting_bigram_v3_wd/0/train_20261102000404.json)
and [WI](../results/thesis/ed/handwriting_bigram_v3_wi/0/train_20261102011808.json).

### Commands and saved evidence

Commands use `python main.py -c <config>` from the repository root.

| Draw | Setting | Launch config | Saved config | Saved metrics |
| --- | --- | --- | --- | --- |
| 0 | WD | [bigram_linguistic_drawn0_wd.yaml](../configs/thesis/ed/size_and_compression_matched/bigram_linguistic_drawn0_wd.yaml) | [train_20261103092340.yaml](../results/thesis/ed/linguistic_bigram_drawn0_wd/0/train_20261103092340.yaml) | [train_20261103092340.json](../results/thesis/ed/linguistic_bigram_drawn0_wd/0/train_20261103092340.json) |
| 0 | WI | [bigram_linguistic_drawn0_wi.yaml](../configs/thesis/ed/size_and_compression_matched/bigram_linguistic_drawn0_wi.yaml) | [train_20261103103617.yaml](../results/thesis/ed/linguistic_bigram_drawn0_wi/0/train_20261103103617.yaml) | [train_20261103103617.json](../results/thesis/ed/linguistic_bigram_drawn0_wi/0/train_20261103103617.json) |
| 1 | WD | [bigram_linguistic_drawn1_wd.yaml](../configs/thesis/ed/size_and_compression_matched/bigram_linguistic_drawn1_wd.yaml) | [train_20261103115048.yaml](../results/thesis/ed/linguistic_bigram_drawn1_wd/0/train_20261103115048.yaml) | [train_20261103115048.json](../results/thesis/ed/linguistic_bigram_drawn1_wd/0/train_20261103115048.json) |
| 1 | WI | [bigram_linguistic_drawn1_wi.yaml](../configs/thesis/ed/size_and_compression_matched/bigram_linguistic_drawn1_wi.yaml) | [train_20261103130413.yaml](../results/thesis/ed/linguistic_bigram_drawn1_wi/0/train_20261103130413.yaml) | [train_20261103130413.json](../results/thesis/ed/linguistic_bigram_drawn1_wi/0/train_20261103130413.json) |
| 2 | WD | [bigram_linguistic_drawn2_wd.yaml](../configs/thesis/ed/size_and_compression_matched/bigram_linguistic_drawn2_wd.yaml) | [train_20261103141840.yaml](../results/thesis/ed/linguistic_bigram_drawn2_wd/0/train_20261103141840.yaml) | [train_20261103141840.json](../results/thesis/ed/linguistic_bigram_drawn2_wd/0/train_20261103141840.json) |
| 2 | WI | [bigram_linguistic_drawn2_wi.yaml](../configs/thesis/ed/size_and_compression_matched/bigram_linguistic_drawn2_wi.yaml) | [train_20261103153222.yaml](../results/thesis/ed/linguistic_bigram_drawn2_wi/0/train_20261103153222.yaml) | [train_20261103153222.json](../results/thesis/ed/linguistic_bigram_drawn2_wi/0/train_20261103153222.json) |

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

- [train_20261103092340.json](../results/thesis/ed/linguistic_bigram_drawn0_wd/0/train_20261103092340.json): SHA-256 `26b32714c9a3a1a67b0c3397cd5b6a20e8fc8b988d42bd139d85788bb19261bc`.
- [train_20261103092340.yaml](../results/thesis/ed/linguistic_bigram_drawn0_wd/0/train_20261103092340.yaml): SHA-256 `a79d328488f8bf1fda1f038898b2edda4da1a583bfd15020dcf2aa239ea78b98`.
- [0.json](../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw0/0.json): SHA-256 `a9d4398fb63508f1e327475db7f283c720be95f6371e158172c1d999d5673866`.
- [selection.json](../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw0/selection.json): SHA-256 `153ab58b0700032d1f7773bdffdd70aba209b70832b835a36dd0c508a17ca4b7`.
- [0.scores.json](../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw0/0.scores.json): SHA-256 `617a29b9b0c236a2585f5852ab25b053d7a9c776e0f93a8d3673ccb80863fe71`.

**Draw 0 WI:**

- [train_20261103103617.json](../results/thesis/ed/linguistic_bigram_drawn0_wi/0/train_20261103103617.json): SHA-256 `b72671ba141a01be804fefe3c5ecbc2b7342ba4c309c1fc725e74c4d2ce426d3`.
- [train_20261103103617.yaml](../results/thesis/ed/linguistic_bigram_drawn0_wi/0/train_20261103103617.yaml): SHA-256 `591f16efa0377db0521470b358ef09aa5163bee06ec0cfc72777779e599b194e`.
- [0.json](../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw0/0.json): SHA-256 `a9d4398fb63508f1e327475db7f283c720be95f6371e158172c1d999d5673866`.
- [selection.json](../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw0/selection.json): SHA-256 `153ab58b0700032d1f7773bdffdd70aba209b70832b835a36dd0c508a17ca4b7`.
- [0.scores.json](../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw0/0.scores.json): SHA-256 `617a29b9b0c236a2585f5852ab25b053d7a9c776e0f93a8d3673ccb80863fe71`.

**Draw 1 WD:**

- [train_20261103115048.json](../results/thesis/ed/linguistic_bigram_drawn1_wd/0/train_20261103115048.json): SHA-256 `f28a026d5055ebb041ad221c9838532583386be15c9859e96161dc0d1ed5c02b`.
- [train_20261103115048.yaml](../results/thesis/ed/linguistic_bigram_drawn1_wd/0/train_20261103115048.yaml): SHA-256 `1f8c344ffd8801ae37edbb11d1b5211a1281710a2718e304f733d6ef5ee36a19`.
- [0.json](../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw1/0.json): SHA-256 `42d41b7463a87bd3b01e5da7bf2e988f5ca062672e008f4ef71a4401712bbe9f`.
- [selection.json](../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw1/selection.json): SHA-256 `fff5b3339423c0be959bef585d88f531b9248b29174f86b81d4af7b74bd59d6d`.
- [0.scores.json](../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw1/0.scores.json): SHA-256 `c90575d2336891bbafaa0c7c24f4ead0c77cca06a85bf96dbe3105f92096d703`.

**Draw 1 WI:**

- [train_20261103130413.json](../results/thesis/ed/linguistic_bigram_drawn1_wi/0/train_20261103130413.json): SHA-256 `b7e259da6957ff699b10f0306184f4aadfc326c00d98d26e643b398db700ef84`.
- [train_20261103130413.yaml](../results/thesis/ed/linguistic_bigram_drawn1_wi/0/train_20261103130413.yaml): SHA-256 `077b99052581fac016a73cbfe75f66a248fff40e05bbc16e89592cdeee9fba7b`.
- [0.json](../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw1/0.json): SHA-256 `42d41b7463a87bd3b01e5da7bf2e988f5ca062672e008f4ef71a4401712bbe9f`.
- [selection.json](../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw1/selection.json): SHA-256 `fff5b3339423c0be959bef585d88f531b9248b29174f86b81d4af7b74bd59d6d`.
- [0.scores.json](../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw1/0.scores.json): SHA-256 `c90575d2336891bbafaa0c7c24f4ead0c77cca06a85bf96dbe3105f92096d703`.

**Draw 2 WD:**

- [train_20261103141840.json](../results/thesis/ed/linguistic_bigram_drawn2_wd/0/train_20261103141840.json): SHA-256 `46857420ab63477e7e2b6704bc082c2808f078c44ba97a0abdfa47eee79f3e76`.
- [train_20261103141840.yaml](../results/thesis/ed/linguistic_bigram_drawn2_wd/0/train_20261103141840.yaml): SHA-256 `f04693ba996ebd5e95a1657b91a270aea5caef7f3ab27628be9bd13da3503137`.
- [0.json](../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw2/0.json): SHA-256 `73f62e2acc4f7f3b150b581678de95beb0378ad22219f71ee3662202e6bfbd9e`.
- [selection.json](../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw2/selection.json): SHA-256 `b762dd966871641292c0d6ee9c41c1593a5246bbdb1aac1de33baf1c86c2f2c6`.
- [0.scores.json](../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw2/0.scores.json): SHA-256 `6e700b96dab24f36dc8a304d0d7024cd1fbe7d7e04bd17e9bc328bdb1fb9a221`.

**Draw 2 WI:**

- [train_20261103153222.json](../results/thesis/ed/linguistic_bigram_drawn2_wi/0/train_20261103153222.json): SHA-256 `8efc5fe71d9adba0df490a91708ebc24adc658c7a0b359ac5a63d81dce602fb8`.
- [train_20261103153222.yaml](../results/thesis/ed/linguistic_bigram_drawn2_wi/0/train_20261103153222.yaml): SHA-256 `1cbf4c28254bfa57d8ab090434cfd50ffd45a09b517671212ff2a0d4c1b89cd1`.
- [0.json](../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw2/0.json): SHA-256 `73f62e2acc4f7f3b150b581678de95beb0378ad22219f71ee3662202e6bfbd9e`.
- [selection.json](../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw2/selection.json): SHA-256 `b762dd966871641292c0d6ee9c41c1593a5246bbdb1aac1de33baf1c86c2f2c6`.
- [0.scores.json](../artifacts/tokenizers/ed/linguistic/bigram_drawn/draw2/0.scores.json): SHA-256 `6e700b96dab24f36dc8a304d0d7024cd1fbe7d7e04bd17e9bc328bdb1fb9a221`.

The planned current-method fold-0 main, letters-only, compression-matched and
drawn-bigram screening blocks are now recorded. Next: rerun the compression
analysis with these current results and extend the main comparisons across
five folds. No training or analysis notebook was launched while recording
these scores.

## 2026-11-21 — DHSD DTLR checkpoint diagnostic

The user requested trying DTLR on DHSD. Created and executed
[DHSD_DTLR_Check.ipynb](../../DTLR/DHSD_DTLR_Check.ipynb) using the existing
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
[outputs/dhsd_dtlr_checkpoint_check_20261121_v1/](../../DTLR/outputs/dhsd_dtlr_checkpoint_check_20261121_v1/)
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
[DHSD_A100_Training.ipynb](../../DTLR/DHSD_A100_Training.ipynb). The
[setup guide](../../DTLR/training/dhsd/README.md) contains exact transfer,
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
[dtlr-dhsd-a100-kit.tar](../../DTLR/outputs/dhsd_a100_setup_20261121_v2/dtlr-dhsd-a100-kit.tar),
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
  [KIT_MANIFEST.json](../../DTLR/outputs/dhsd_a100_setup_20261121_v2/kit/KIT_MANIFEST.json).
- [Verification limits](../../DTLR/training/dhsd/VERIFICATION.md) distinguish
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
| 1 (`DHSD-manual-joins-v1`) | [DHSD_manual_joins.xlsx](../outputs/dhsd-manual-joins-20261128/DHSD_manual_joins.xlsx) | 24 | 8 | 316 | 94 | 220 | 2 | 0 |
| 2 (`DHSD-manual-joins-v2`) | [DHSD_manual_joins_batch_2.xlsx](../outputs/dhsd-manual-joins-20261128/DHSD_manual_joins_batch_2.xlsx) | 32 | 8 new | 444 | 140 | 304 | 0 | 0 |
| 3 (`DHSD-manual-joins-v3`) | [DHSD_manual_joins_batch_3.xlsx](../outputs/dhsd-manual-joins-20261128/DHSD_manual_joins_batch_3.xlsx) | 144 | 27 | 2,021 | 478 | 1,527 | 16 | 0 |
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

- [DHSD_manual_joins.xlsx](../outputs/dhsd-manual-joins-20261128/DHSD_manual_joins.xlsx):
  SHA-256 `ba5976c75cad4359cc85d3b6fc2cc72495c3a663e9de5246ef081449161365cf`.
- [DHSD_manual_joins_batch_2.xlsx](../outputs/dhsd-manual-joins-20261128/DHSD_manual_joins_batch_2.xlsx):
  SHA-256 `84a6334f34225d25900e08f9386de96cd08186065389871aa36678229c6715d5`.
- [DHSD_manual_joins_batch_3.xlsx](../outputs/dhsd-manual-joins-20261128/DHSD_manual_joins_batch_3.xlsx):
  SHA-256 `4f620d2df6f7d5c3fce47bc34fb39dd921cfd10151f36fc28d4953a5619af62e`.
- [dhsd_manual_bigram_v0.json](../outputs/dhsd-manual-joins-20261128/tokenizer-v0/dhsd_manual_bigram_v0.json):
  SHA-256 `85670e0f2f4f231cb770601e2d091f5840235c490bad1d0fb6d0b2567e6124f4`.
- [dhsd_manual_bigram_v0.scores.json](../outputs/dhsd-manual-joins-20261128/tokenizer-v0/dhsd_manual_bigram_v0.scores.json):
  SHA-256 `75c59ec47d8706ae74adce63b3453e575716a9b2711aa069aa25e0743d3310ac`.
- [manual_join_evidence.json](../outputs/dhsd-manual-joins-20261128/tokenizer-v0/manual_join_evidence.json):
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

- Artifact: [artifacts/evidence/dhsd/dhsd_manual_joins_v1.json](../artifacts/evidence/dhsd/dhsd_manual_joins_v1.json)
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

- Configs: [configs/thesis/onhw/dhsd_manual_pilot/](../configs/thesis/onhw/dhsd_manual_pilot/)
  (`bigram_handwriting_{wd,wi}.yaml`, `bigram_linguistic_{wd,wi}.yaml`,
  matching B0: `BLConv-B + BiLSTM-B + CTC`, `size_batch: 64`, 300 epochs,
  seed 42, greedy `tokenizer: bigram`).
- [dhsd_manual_joins_v1.json](../artifacts/evidence/dhsd/dhsd_manual_joins_v1.json):
  SHA-256 `51c0aad69c8fb0799beddad18f19b4fc693d6d6c0e596fc6f6f42894ef7fea59`.
- [handwriting/dhsd_manual_bigram_v1/0.json](../artifacts/tokenizers/onhw/handwriting/dhsd_manual_bigram_v1/0.json):
  SHA-256 `013224d0e590110ddf0fc2c632e560eacbff16502d3e8db877165ba3d0eac597`.
- [handwriting/dhsd_manual_bigram_v1/0.scores.json](../artifacts/tokenizers/onhw/handwriting/dhsd_manual_bigram_v1/0.scores.json):
  SHA-256 `719d2243713dc088c9eeb972d7b588dbb9e12414dd564b9fbdc0f972f28732f8`.
- [linguistic/dhsd_bigram_v1/0.json](../artifacts/tokenizers/onhw/linguistic/dhsd_bigram_v1/0.json):
  SHA-256 `da1645b3e76edc8e0d15934f5f79c06cd5f4edb32998136da2781a9bdf7775a7`.
- [linguistic/dhsd_bigram_v1/0.scores.json](../artifacts/tokenizers/onhw/linguistic/dhsd_bigram_v1/0.scores.json):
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
| WI/RH f0 | DHSD Linguistic Bigram (`dhsd_bigram_v1`) | 75 | [16.3002](../results/thesis/onhw/dhsd_manual_pilot/linguistic_bigram_v1_wi/0/train_20261203190741.json) | 27.5132 | 272 | 27.4376 (274) | 16.5391 / 27.7400 |
| WI/RH f0 | DHSD Handwriting Bigram (`dhsd_manual_bigram_v1`) | 75 | [15.9885](../results/thesis/onhw/dhsd_manual_pilot/handwriting_bigram_v1_wi/0/train_20261203172736.json) | 27.0975 | 284 | 27.0975 (284) | 16.0197 / 27.1731 |
| WD/RH f0 | B0 Character reference (`cv_workstation/0`) | 60 | 12.4899 | 35.5639 | 259 | 35.4051 (271) | — |
| WD/RH f0 | DHSD Linguistic Bigram (`dhsd_bigram_v1`, resumed ep 122) | 75 | [15.6308](../results/thesis/onhw/dhsd_manual_pilot/linguistic_bigram_v1_wd/0/train_20261203224056.json) | 40.8062 | 286 | 40.5083 (252) | 15.6694 / 40.8856 |
| WD/RH f0 | DHSD Handwriting Bigram (`dhsd_manual_bigram_v1`, resumed ep 176) | 75 | [15.1015](../results/thesis/onhw/dhsd_manual_pilot/handwriting_bigram_v1_wd/0/train_20261205205113.json) | 38.8205 | 285 | 38.8006 (278) | 15.1190 / 38.8006 |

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
- [train_20261203172736.json](../results/thesis/onhw/dhsd_manual_pilot/handwriting_bigram_v1_wi/0/train_20261203172736.json):
  SHA-256 `35f77b84547254dd51c4c3a5f3cfb2b5881cd242fad99add1ae8648e41d8734c`.
- [train_20261203172736.yaml](../results/thesis/onhw/dhsd_manual_pilot/handwriting_bigram_v1_wi/0/train_20261203172736.yaml):
  SHA-256 `ef245d4da89357af00003479996db03c39890ea0df19de1798164e0ccca889ac`.
- `checkpoints/best_cer.pth` (and `best_wer.pth`, epoch 284):
  SHA-256 `1a7519aa1fb4f78f1dd7aea9d6046966694a553e6d921c85d00c396a43b415f2`.

**Linguistic Bigram WI (`linguistic_bigram_v1_wi`, 300/300 epochs):**

- Code commit: `4fdcad2` (`dhsd-image-evidence`).
- [train_20261203190741.json](../results/thesis/onhw/dhsd_manual_pilot/linguistic_bigram_v1_wi/0/train_20261203190741.json):
  SHA-256 `ff1436539cb5daa908dbdca8b8c71b72db1435c5b7978c39d40b181d758e10ff`.
- [train_20261203190741.yaml](../results/thesis/onhw/dhsd_manual_pilot/linguistic_bigram_v1_wi/0/train_20261203190741.yaml):
  SHA-256 `6680258bed96134668a5315c2051084304865b354bbdbc6bc2edeea32076031e`.
- `checkpoints/best_cer.pth` (epoch 272):
  SHA-256 `199ad1a97d64a20316fe816a493fa92217f5439b456a6444a9d03a2d499616f9`.
- `checkpoints/best_wer.pth` (epoch 274):
  SHA-256 `6b9cae874c69c818649c8c7b43e9291a6ec3ce037b6ebd55df11ecefca28471b`.

**Linguistic Bigram WD (`linguistic_bigram_v1_wd`, 300/300 epochs; resumed at epoch 122):**

- Code commit: `4fdcad2` (`dhsd-image-evidence`).
- Pre-resume segment (`0..121`): `train_20261203215335.json`
  (SHA-256 `16361db0f5a81d761fc3109160c9f0ccae8a4586117fc9e4003cc5e97b14f324`).
- Full 300-epoch metrics [train_20261203224056.json](../results/thesis/onhw/dhsd_manual_pilot/linguistic_bigram_v1_wd/0/train_20261203224056.json):
  SHA-256 `b3f2e51f383fe360026475ce2275f0db445952cd4beade8e103205660bcb695c`.
- Resolved resume config [train_20261203224056.yaml](../results/thesis/onhw/dhsd_manual_pilot/linguistic_bigram_v1_wd/0/train_20261203224056.yaml):
  SHA-256 `f5acc136a7d1c2478439bb9e3cc95115336fda7fa46b8a770a6a88179430fc3a`.
- `checkpoints/best_cer.pth` (epoch 286):
  SHA-256 `b124b9c8e8c3f60c2b653149f21b63488d2dc468d59217cc35a14bf16bee4c0d`.
- `checkpoints/best_wer.pth` (epoch 252):
  SHA-256 `f7d55951e167481868c4911f17b0fd2eb5dae49d55607c014c55b4d27e5bf5b8`.

**Handwriting Bigram WD (`handwriting_bigram_v1_wd`, 300/300 epochs; resumed at epoch 176 on 2026-12-05):**

- Code commits: `4fdcad2` (epochs `0..175`), `1906a0f` (resume epochs `176..299`, `dhsd-image-evidence`, training/model code unchanged).
- Pre-resume segment (`0..175`): `train_20261203205035.json`
  (SHA-256 `a1cd90e5e7861ae2274d318931171f4f4c083280afedea4626ccd1a8c643514b`).
- Full 300-epoch metrics [train_20261205205113.json](../results/thesis/onhw/dhsd_manual_pilot/handwriting_bigram_v1_wd/0/train_20261205205113.json):
  SHA-256 `b0c2c527ea4b61692ff4a707c7abb2bf7ea7351a049d4d7732e2a03f90bf0481`.
- Resolved resume config [train_20261205205113.yaml](../results/thesis/onhw/dhsd_manual_pilot/handwriting_bigram_v1_wd/0/train_20261205205113.yaml):
  SHA-256 `b912daacf0b9e9e6e9a711a0e7f3029ed2a38da13e8e1c4d331615cb51ce6b42`.
- Resume log [train_20261205205113.log](../results/thesis/onhw/dhsd_manual_pilot/handwriting_bigram_v1_wd/0/train_20261205205113.log):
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
| WI/RH f0 | External DHSD Linguistic (`dhsd_bigram_v1`) | 75 | 1.1559 | [16.3002](../results/thesis/onhw/dhsd_manual_pilot/linguistic_bigram_v1_wi/0/train_20261203190741.json) | 27.5132 | 272 | 27.4376 (274) | 16.5391 / 27.7400 |
| WI/RH f0 | In-domain OnHW Linguistic (`onhw_wi_bigram_v1`) | 75 | 1.2202 | [16.3625](../results/thesis/onhw/dhsd_manual_pilot/onhw_linguistic_bigram_v1_wi/0/train_20261205215420.json) | 26.9652 | 284 | 26.9652 (284) | 16.5495 / 27.1731 |
| WI/RH f0 | **DHSD Handwriting (`dhsd_manual_bigram_v1`)** | 75 | 1.1687 | [15.9885](../results/thesis/onhw/dhsd_manual_pilot/handwriting_bigram_v1_wi/0/train_20261203172736.json) | 27.0975 | 284 | 27.0975 (284) | 16.0197 / 27.1731 |
| WD/RH f0 | B0 Character reference (`cv_workstation/0`) | 60 | 1.0000 | 12.4899 | 35.5639 | 259 | 35.4051 (271) | — |
| WD/RH f0 | External DHSD Linguistic (`dhsd_bigram_v1`, resumed ep 122) | 75 | 1.1579 | [15.6308](../results/thesis/onhw/dhsd_manual_pilot/linguistic_bigram_v1_wd/0/train_20261203224056.json) | 40.8062 | 286 | 40.5083 (252) | 15.6694 / 40.8856 |
| WD/RH f0 | In-domain OnHW Linguistic (`onhw_wd_bigram_v1`) | 75 | 1.2222 | [16.1426](../results/thesis/onhw/dhsd_manual_pilot/onhw_linguistic_bigram_v1_wd/0/train_20261205234115.json) | 39.6346 | 261 | 39.0786 (283) | 16.2933 / 39.2176 |
| WD/RH f0 | **DHSD Handwriting (`dhsd_manual_bigram_v1`, resumed ep 176)** | 75 | 1.1749 | [15.1015](../results/thesis/onhw/dhsd_manual_pilot/handwriting_bigram_v1_wd/0/train_20261205205113.json) | 38.8205 | 285 | 38.8006 (278) | 15.1190 / 38.8006 |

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
- Tokenizer [onhw_wi_bigram_v1/0.json](../artifacts/tokenizers/onhw/linguistic/onhw_wi_bigram_v1/0.json):
  SHA-256 `7cfcef096330fe2f8ea40ee427c30ebf6da23248e8a45f334dac56db975cc421`;
  `0.scores.json`: SHA-256 `ba2499e9c91c84c29da79011f62aa372433c2f1d54376961c274b532c26c440d`.
- Metrics [train_20261205215420.json](../results/thesis/onhw/dhsd_manual_pilot/onhw_linguistic_bigram_v1_wi/0/train_20261205215420.json):
  SHA-256 `9a15c121515e94f5d55a0a143e5084d8df8e03407c478c0a554eff0539a942cd`.
- Resolved config [train_20261205215420.yaml](../results/thesis/onhw/dhsd_manual_pilot/onhw_linguistic_bigram_v1_wi/0/train_20261205215420.yaml):
  SHA-256 `e9cffae673a2ac8ed80437add17eb6be6373755c0f84a6492e5c1ef1a1dd7a73`.
- Log [train_20261205215420.log](../results/thesis/onhw/dhsd_manual_pilot/onhw_linguistic_bigram_v1_wi/0/train_20261205215420.log):
  SHA-256 `193fb8a30c03991c98e47e9402ee16cb3f1af31e8f8dcb71c8bc471164c4c43a`.
- Predictions `train_preds_20261205215420.json`:
  SHA-256 `cc2d713fbf3f9bd459e5554e0da9098b24d6f2a62349d6f7609715e577e57c4f`.
- `checkpoints/best_cer.pth` (and `best_wer.pth`, epoch 284):
  SHA-256 `5cb9f34c16226b5dd719930f2c472035ebbc192056a01408add03d8a34ccf59d`.

**In-domain OnHW Linguistic Bigram WD (`onhw_linguistic_bigram_v1_wd`, 300/300 epochs):**

- Code commit: `1906a0f` (`dhsd-image-evidence`).
- Tokenizer [onhw_wd_bigram_v1/0.json](../artifacts/tokenizers/onhw/linguistic/onhw_wd_bigram_v1/0.json):
  SHA-256 `5ffcd130bbb14a99a8d157100442ad658c0cd1a14826463342746fbb852bf17f`;
  `0.scores.json`: SHA-256 `67ce56ba128ab58bed301e3551fe962132f92d9064ceedf00e7ef4bfa5050830`.
- Metrics [train_20261205234115.json](../results/thesis/onhw/dhsd_manual_pilot/onhw_linguistic_bigram_v1_wd/0/train_20261205234115.json):
  SHA-256 `4693bd233f39258068ed9d47f53055785a8fb796d28ada75b0fccf4c6590349d`.
- Resolved config [train_20261205234115.yaml](../results/thesis/onhw/dhsd_manual_pilot/onhw_linguistic_bigram_v1_wd/0/train_20261205234115.yaml):
  SHA-256 `f77e9467beaa73f711eb4fc3337b2df0613365fe581e77aa39b7b72a45f3f2ac`.
- Log [train_20261205234115.log](../results/thesis/onhw/dhsd_manual_pilot/onhw_linguistic_bigram_v1_wd/0/train_20261205234115.log):
  SHA-256 `6fde9a74f4ef28311f38ef0bd3316b1cbb9c02b45ac850aa12cc0ce638efcc94`.
- Predictions `train_preds_20261205234115.json`:
  SHA-256 `f92930f4391e1687bfa68772c853e8cbcc9b03824ba7d6a2ef3ebe5ad9aef68b`.
- `checkpoints/best_cer.pth` (epoch 261):
  SHA-256 `66494828e3681b3cefb8ee5ef66f5c7257aa5c2c97772b3cd3037ce0e9bdfa41`.
- `checkpoints/best_wer.pth` (epoch 283):
  SHA-256 `4358d23146a73267920379da2028861c19ed1b1432789b21bd62d632c7b0247a`.

## 2026-12-06 — Zero-shot IAM DTLR validation on 2,781 DHSD human joins and frozen ScaDS.AI German tokenizer suite

Merged `dhsd-image-evidence` into `handwriting-tokenizers-v1` (fast-forward to
`177c2cb`), validated zero-shot IAM DTLR + `dominant-core-v3` against all 2,781
manually labeled DHSD boundaries, extracted automatic German connectivity
evidence from 4,858 clean ScaDS.AI prose lines, and froze six matched OnHW
tokenizers (Bigram, BPE, Unigram) plus twelve B0-matched fold-0 recognition
configs under [D027](DECISIONS.md#d027--automatic-german-construction-using-validated-scadsai-dtlr-evidence).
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
  [artifacts/evidence/scadsai/scadsai_connectivity_v1.json.gz](../artifacts/evidence/scadsai/scadsai_connectivity_v1.json.gz)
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

- Configs: [configs/thesis/onhw/scadsai_subword_comparison/](../configs/thesis/onhw/scadsai_subword_comparison/)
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
| WI/RH f0 | ScaDS.AI Linguistic Bigram (`scadsai_bigram_v1`) | 145 | 1.4712 (85/85) | [16.1062](../results/thesis/onhw/scadsai_v1/linguistic_bigram_v1_wi/0/train_20261206213100.json) | 25.6047 | 252 | 25.2834 (254) | 16.4906 / 25.7370 |
| WI/RH f0 | ScaDS.AI Handwriting Bigram (`scadsai_bigram_v1`) | 145 | 1.2860 (72/85) | [16.3902](../results/thesis/onhw/scadsai_v1/handwriting_bigram_v1_wi/0/train_20261206194735.json) | 25.8125 | 281 | 25.7370 (287) | 16.4595 / 25.8503 |
| WD/RH f0 | B0 Character ref (`cv_workstation/0`) | 60 | 1.0000 | 12.4899 | 35.5639 | 259 | 35.4051 (271) | — |
| WD/RH f0 | ScaDS.AI Linguistic Bigram (`scadsai_bigram_v1`) | 145 | 1.4787 (85/85) | [21.3237](../results/thesis/onhw/scadsai_v1/linguistic_bigram_v1_wd/0/train_20261207161617.json) | 42.0175 | 256 | 41.9778 (294) | 21.5480 / 42.0373 |
| WD/RH f0 | **ScaDS.AI Handwriting Bigram (`scadsai_bigram_v1`)** | 145 | 1.2885 (71/85) | [18.0776](../results/thesis/onhw/scadsai_v1/handwriting_bigram_v1_wd/0/train_20261207143515.json) | **40.2899** | 293 | **40.2899 (291)** | 18.0916 / 40.2899 |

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

- Metrics [train_20261206194735.json](../results/thesis/onhw/scadsai_v1/handwriting_bigram_v1_wi/0/train_20261206194735.json):
  SHA-256 `2e42a00d0f361096816fac6d7a145a4ca256fb98ccea5ffca7b9f0e7b5a8d106`.
- Config [train_20261206194735.yaml](../results/thesis/onhw/scadsai_v1/handwriting_bigram_v1_wi/0/train_20261206194735.yaml):
  SHA-256 `a30836952483b4db2b321969bc802d8139a6b31ae719964fd589103646a7f8ef`.
- Log [train_20261206194735.log](../results/thesis/onhw/scadsai_v1/handwriting_bigram_v1_wi/0/train_20261206194735.log):
  SHA-256 `4e3a97097c9e486c63cb4088b20781a9868cffe1292efa482b500ff6b3c5b035`.
- Predictions `train_preds_20261206194735.json`:
  SHA-256 `42916464241b9ba2dae9d8ba18b5cc5b34e084322c17800e5c7695ac30946349`.
- `checkpoints/best_cer.pth` (ep 281): `0d0dae75badc4b5b04549a175c98f1d33792b3a3230f73c00efd6ea5dd245cc5`.
- `checkpoints/best_wer.pth` (ep 287): `2d3deb6c1cc105b75975e8399382c23aca2d4a217b574faf9e5682195ce45334`.

**ScaDS.AI Linguistic Bigram WI (`linguistic_bigram_v1_wi`, 300/300 epochs):**

- Metrics [train_20261206213100.json](../results/thesis/onhw/scadsai_v1/linguistic_bigram_v1_wi/0/train_20261206213100.json):
  SHA-256 `eb2477fc8c35f9099eb779b5e389c9072df0f60eadcec698fcfa3e0db2d453eb`.
- Config [train_20261206213100.yaml](../results/thesis/onhw/scadsai_v1/linguistic_bigram_v1_wi/0/train_20261206213100.yaml):
  SHA-256 `2bcf07944488dd1a13f26e39a93ea835a364460ec46715809b3d03aa749538b9`.
- Log [train_20261206213100.log](../results/thesis/onhw/scadsai_v1/linguistic_bigram_v1_wi/0/train_20261206213100.log):
  SHA-256 `13cf5269002b85aae4a0306bdbf7cd218c235973de20c278b0ed0b345e9f0ab0`.
- Predictions `train_preds_20261206213100.json`:
  SHA-256 `8486c4eddb5e3d21de666244fa7b6f42a67044292b17137787c33ac9a9659518`.
- `checkpoints/best_cer.pth` (ep 252): `2a4165356d6126390896de109ec74db5e6a669a989699063cbb8a1f4dcbd395d`.
- `checkpoints/best_wer.pth` (ep 254): `0596437b2ef7500ecbb6a9f0f41d50dae76b5f9c5b9d3bea1c2b894a5a00c240`.

**ScaDS.AI Handwriting Bigram WD (`handwriting_bigram_v1_wd`, 300/300 epochs):**

- Metrics [train_20261207143515.json](../results/thesis/onhw/scadsai_v1/handwriting_bigram_v1_wd/0/train_20261207143515.json):
  SHA-256 `87a729e6fe0b01b2f08724d7b9b2c55076730aca371f624e31758097c164e7d9`.
- Config [train_20261207143515.yaml](../results/thesis/onhw/scadsai_v1/handwriting_bigram_v1_wd/0/train_20261207143515.yaml):
  SHA-256 `9ae82aba13f1b547b576d5c440297e1f211d30f9d52043a3f607614d7476e1df`.
- Log [train_20261207143515.log](../results/thesis/onhw/scadsai_v1/handwriting_bigram_v1_wd/0/train_20261207143515.log):
  SHA-256 `1a4eadeacc3e5e7b62afd35f83891c6eae92510d523ec9f6787cd4769947b11f`.
- Predictions `train_preds_20261207143515.json`:
  SHA-256 `c342e611f2858be1b9deb25d45d065c1f6cb4e73a1ae770d5b55239067597ed6`.
- `checkpoints/best_cer.pth` (ep 293): `e5d79db1753e965da2935d3ca2267cb6d67ea03fc068ba94ede7ed58db74480d`.
- `checkpoints/best_wer.pth` (ep 291): `17214a09a5211354ca3672ad18d0b92a70285501bae515f62266cb228efff755`.

**ScaDS.AI Linguistic Bigram WD (`linguistic_bigram_v1_wd`, 300/300 epochs):**

- Metrics [train_20261207161617.json](../results/thesis/onhw/scadsai_v1/linguistic_bigram_v1_wd/0/train_20261207161617.json):
  SHA-256 `38c99abf5ef1efc23c67e148f0cfbfa6fa70accbbb5dcb4cf0c707585bbcfc94`.
- Config [train_20261207161617.yaml](../results/thesis/onhw/scadsai_v1/linguistic_bigram_v1_wd/0/train_20261207161617.yaml):
  SHA-256 `34b1a270d4f39da32ba122c469a198d2123f62a22d498a71b780f36705ce5f04`.
- Log [train_20261207161617.log](../results/thesis/onhw/scadsai_v1/linguistic_bigram_v1_wd/0/train_20261207161617.log):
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
| WI/RH f0 | ScaDS.AI Linguistic BPE (`scadsai_bpe_v1`) | 145 | 1.4180 (73/85) | [16.8369](../results/thesis/onhw/scadsai_v1/linguistic_bpe_v1_wi/0/train_20261208203601.json) | **26.8330** | 287 | **26.8330 (287)** | 16.8646 / 26.8896 |
| WI/RH f0 | **ScaDS.AI Handwriting BPE (`scadsai_bpe_v1`)** | 145 | 1.3095 (65/85) | [15.9400](../results/thesis/onhw/scadsai_v1/handwriting_bpe_v1_wi/0/train_20261207212433.json) | 27.0975 | 275 | 27.0975 (275) | 16.2552 / 27.4376 |
| WD/RH f0 | B0 Character ref (`cv_workstation/0`) | 60 | 1.0000 | 12.4899 | 35.5639 | 259 | 35.4051 (271) | — |
| WD/RH f0 | ScaDS.AI Linguistic BPE (`scadsai_bpe_v1`) | 145 | 1.4213 (73/85) | [17.8427](../results/thesis/onhw/scadsai_v1/linguistic_bpe_v1_wd/0/train_20261209145814.json) | 40.8459 | 280 | 40.6871 (282) | 18.0250 / 41.0048 |
| WD/RH f0 | **ScaDS.AI Handwriting BPE (`scadsai_bpe_v1`)** | 145 | 1.3136 (65/85) | [16.2267](../results/thesis/onhw/scadsai_v1/handwriting_bpe_v1_wd/0/train_20261209131729.json) | **40.0318** | 281 | **39.9126 (277)** | 16.2898 / 40.0318 |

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

- Metrics [train_20261207212433.json](../results/thesis/onhw/scadsai_v1/handwriting_bpe_v1_wi/0/train_20261207212433.json):
  SHA-256 `6f9d02a239af4b4db928a4bd3cfc836ae4c8da8aff341488ba2ea9b795e48463`.
- Config [train_20261207212433.yaml](../results/thesis/onhw/scadsai_v1/handwriting_bpe_v1_wi/0/train_20261207212433.yaml):
  SHA-256 `6828e894ab162f28aa1883f36af60278bd5f8bc36034da7e8a3b1dab8a0cf06e`.
- Log [train_20261207212433.log](../results/thesis/onhw/scadsai_v1/handwriting_bpe_v1_wi/0/train_20261207212433.log):
  SHA-256 `7b2b7c258a79e1f1348a5cac0fa3972830df9fe38612ec106e942df6e96531b8`.
- Predictions `train_preds_20261207212433.json`:
  SHA-256 `72e67959297e14852c11f65ebfb1e4202ffec2cd282dc58f4df214f3327fe817`.
- `checkpoints/best_cer.pth` (and `best_wer.pth`, ep 275):
  `cd0fbfd76d6b48ad1b4a6af1386307e935c34cd9ff57b343a9d61c527895916c`.

**ScaDS.AI Linguistic BPE WI (`linguistic_bpe_v1_wi`, 300/300 epochs):**

- Metrics [train_20261208203601.json](../results/thesis/onhw/scadsai_v1/linguistic_bpe_v1_wi/0/train_20261208203601.json):
  SHA-256 `ed7481ad2a9509e93de3c8b007410e336e2d34627c92e4bfd5c2304cf6dc0368`.
- Config [train_20261208203601.yaml](../results/thesis/onhw/scadsai_v1/linguistic_bpe_v1_wi/0/train_20261208203601.yaml):
  SHA-256 `185c0a09783ef3f5b6e4a7687767bc00dc36d8652f0474d88a1adf834e2277c3`.
- Log [train_20261208203601.log](../results/thesis/onhw/scadsai_v1/linguistic_bpe_v1_wi/0/train_20261208203601.log):
  SHA-256 `57f87bf2a5276bac2d0f4506501091381a4a9f26204ffca3ae2b7c5bbde797d6`.
- Predictions `train_preds_20261208203601.json`:
  SHA-256 `4a1536835fa43bb5796418341ae71a2fa76bf4c19fefe1e9094dfc8e5f6bf784`.
- `checkpoints/best_cer.pth` (and `best_wer.pth`, ep 287):
  `066a05f1afbbcbb51ef1e9d6d299a7a977e2fad989c3a5774e7df4bc4da36466`.

**ScaDS.AI Handwriting BPE WD (`handwriting_bpe_v1_wd`, 300/300 epochs, completed 2026-12-09):**

- Metrics [train_20261209131729.json](../results/thesis/onhw/scadsai_v1/handwriting_bpe_v1_wd/0/train_20261209131729.json):
  SHA-256 `763b9afff20a0dfd15034700c364e0a713dca801ae0b04133ae9659559dd7d0c`.
- Config [train_20261209131729.yaml](../results/thesis/onhw/scadsai_v1/handwriting_bpe_v1_wd/0/train_20261209131729.yaml):
  SHA-256 `68ce522732e2066fe4035b516d693010fe7727539fcfb493215e378a228690c0`.
- Log [train_20261209131729.log](../results/thesis/onhw/scadsai_v1/handwriting_bpe_v1_wd/0/train_20261209131729.log):
  SHA-256 `26f5dcef95a4d10b49d7b498e4cae814b45d96b632475ebc4769770f9976c1e0`.
- Predictions `train_preds_20261209131729.json`:
  SHA-256 `0925d0dab3102efbdeec1ccc2c04ab7bd95c2d0108de8f5524d8f9cd8e205388`.
- `checkpoints/best_cer.pth` (ep 281): `6152e9693a4792ca4910ee7fd3dc8a5ad94c9b603095c2d693937ac5d2f2234d`.
- `checkpoints/best_wer.pth` (ep 277): `64d9ea5bdb3d2f3b6dab36e66be414ddbe6c9b8c4b0307dd104207b36471ca4f`.

**ScaDS.AI Linguistic BPE WD (`linguistic_bpe_v1_wd`, 300/300 epochs, completed 2026-12-09):**

- Metrics [train_20261209145814.json](../results/thesis/onhw/scadsai_v1/linguistic_bpe_v1_wd/0/train_20261209145814.json):
  SHA-256 `86ac7285a8b00b5e9e0415ebd80a277b0a5861f338864e515b437382dcec8d3d`.
- Config [train_20261209145814.yaml](../results/thesis/onhw/scadsai_v1/linguistic_bpe_v1_wd/0/train_20261209145814.yaml):
  SHA-256 `05ead19118c185425a4c01692b28f7209c7060c9ba9937defed313691bb99e21`.
- Log [train_20261209145814.log](../results/thesis/onhw/scadsai_v1/linguistic_bpe_v1_wd/0/train_20261209145814.log):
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
| WI/RH f0 | **ScaDS.AI Linguistic Unigram (`scadsai_unigram_v1`)** | 96 | 1.2243 (25/36) | [16.1270](../results/thesis/onhw/scadsai_v1/linguistic_unigram_v1_wi/0/train_20261209183204.json) | **27.0975** | 270 | **27.0030 (269)** | 16.2344 / 27.1353 |
| WI/RH f0 | ScaDS.AI Handwriting Unigram (`scadsai_unigram_v1`) | 96 | 1.1435 (25/36) | [16.2309](../results/thesis/onhw/scadsai_v1/handwriting_unigram_v1_wi/0/train_20261209164907.json) | 27.1731 | 255 | 27.1731 (255) | 16.5218 / 27.6266 |
| WD/RH f0 | B0 Character ref (`cv_workstation/0`) | 60 | 1.0000 | 12.4899 | 35.5639 | 259 | 35.4051 (271) | — |
| WD/RH f0 | **ScaDS.AI Linguistic Unigram (`scadsai_unigram_v1`)** | 96 | 1.2235 (25/36) | [15.0594](../results/thesis/onhw/scadsai_v1/linguistic_unigram_v1_wd/0/train_20261210161333.json) | **39.1183** | 273 | **39.1183 (273)** | 15.1576 / 39.1581 |
| WD/RH f0 | ScaDS.AI Handwriting Unigram (`scadsai_unigram_v1`) | 96 | 1.1372 (25/36) | [17.4116](../results/thesis/onhw/scadsai_v1/handwriting_unigram_v1_wd/0/train_20261209205150.json) | 40.3495 | 247 | 39.2176 (279) | 17.4782 / 39.4162 |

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

- Metrics [train_20261209164907.json](../results/thesis/onhw/scadsai_v1/handwriting_unigram_v1_wi/0/train_20261209164907.json):
  SHA-256 `f214039e68cb2fc1abd33623dab8b119a64b0cf2122f6f151f7536651b75a82c`.
- Config [train_20261209164907.yaml](../results/thesis/onhw/scadsai_v1/handwriting_unigram_v1_wi/0/train_20261209164907.yaml):
  SHA-256 `771af538986b865cd38bf933e2467f9c6167d7b83118f11f1fd43bc344c03a1a`.
- Log [train_20261209164907.log](../results/thesis/onhw/scadsai_v1/handwriting_unigram_v1_wi/0/train_20261209164907.log):
  SHA-256 `08731af98c569f92e4740abebfad2f29f433ea7833823a4b0ed05b35ad5fe85b`.
- Predictions `train_preds_20261209164907.json`:
  SHA-256 `7b565f809b93bbc9b7c519157e3d20b7832b05aeecd6a95ee380f31b7a7d8fec`.
- `checkpoints/best_cer.pth` (and `best_wer.pth`, ep 255):
  `f4e0c810e84a4ed31ced7761e8b7174b02133c4c4ce59eff499dff86f441b8cb`.

**ScaDS.AI Linguistic Unigram WI (`linguistic_unigram_v1_wi`, 300/300 epochs):**

- Metrics [train_20261209183204.json](../results/thesis/onhw/scadsai_v1/linguistic_unigram_v1_wi/0/train_20261209183204.json):
  SHA-256 `86e9981fc14719853df09d081a26d39063c30e1fb963bbfe7008c6f9a9620e6a`.
- Config [train_20261209183204.yaml](../results/thesis/onhw/scadsai_v1/linguistic_unigram_v1_wi/0/train_20261209183204.yaml):
  SHA-256 `f4ff506fde432c1646ab3d0c41f813c5a231a59088c75390dfeb61a1b916ff44`.
- Log [train_20261209183204.log](../results/thesis/onhw/scadsai_v1/linguistic_unigram_v1_wi/0/train_20261209183204.log):
  SHA-256 `a9dd8293f2c931f9f22ec74d9c9aa92be4850c1224429c274a8c108931d545a7`.
- Predictions `train_preds_20261209183204.json`:
  SHA-256 `55a24ce7006c774dce6c7f8b4476d653bb51dd29799d45c8ffa950e1acd2c440`.
- `checkpoints/best_cer.pth` (ep 270): `11fea2ef4726f3e5dc0f1c851f6e7ab5b23db3847d5eefa15274c729a4926657`.
- `checkpoints/best_wer.pth` (ep 269): `f7b01c1405a2f62e7a5ed58bfb7ff98c16f392bb9394de064a6cfeadb5c43dc6`.

**ScaDS.AI Handwriting Unigram WD (`handwriting_unigram_v1_wd`, 300/300 epochs):**

- Metrics [train_20261209205150.json](../results/thesis/onhw/scadsai_v1/handwriting_unigram_v1_wd/0/train_20261209205150.json):
  SHA-256 `796a6b0bb692e2dffbf4a0d38a347fb052d390a6d45176ef139e4ac253a98ff1`.
- Config [train_20261209205150.yaml](../results/thesis/onhw/scadsai_v1/handwriting_unigram_v1_wd/0/train_20261209205150.yaml):
  SHA-256 `b449974aa102ea5fa4411a2e3b7200d544a6ae88d0d2307553ff030934fac7eb`.
- Log [train_20261209205150.log](../results/thesis/onhw/scadsai_v1/handwriting_unigram_v1_wd/0/train_20261209205150.log):
  SHA-256 `0dc8c8667d6749957c8b4b8d58e10134cafa5031a0da18d8d320f5e0df902472`.
- Predictions `train_preds_20261209205150.json`:
  SHA-256 `e48c2067e0aad127e62ba72a3d63d5b3a3c179eed0e036f5d4a357a4541959ee`.
- `checkpoints/best_cer.pth` (ep 247): `c61784217a45c86244075b61dfe4a1d5c3f87047a2c7821e2add188ae210aa0e`.
- `checkpoints/best_wer.pth` (ep 279): `b1dd6761e32298a36ca3f2e84d68fa16b1d7b21d1cef8de5ce0b0bef35b04202`.

**ScaDS.AI Linguistic Unigram WD (`linguistic_unigram_v1_wd`, 300/300 epochs):**

- Metrics [train_20261210161333.json](../results/thesis/onhw/scadsai_v1/linguistic_unigram_v1_wd/0/train_20261210161333.json):
  SHA-256 `c1ffdfbe0c50b98e266042b0521144634e5ebd0d74420a25448397a8238dfec6`.
- Config [train_20261210161333.yaml](../results/thesis/onhw/scadsai_v1/linguistic_unigram_v1_wd/0/train_20261210161333.yaml):
  SHA-256 `7e4abacfdfb475d221e17bd57243ed6c40953e43fc95a10fda492e2664b98a53`.
- Log [train_20261210161333.log](../results/thesis/onhw/scadsai_v1/linguistic_unigram_v1_wd/0/train_20261210161333.log):
  SHA-256 `7ac22e3a581869e414a382421192398abcc96d1bb39e3fc5e2e5062b7bebcb1a`.
- Predictions `train_preds_20261210161333.json`:
  SHA-256 `f48faadb998987a3157925fc1c0cb66275b390d6cb262ac65adc6efa5957e1b8`.
- `checkpoints/best_cer.pth` (and `best_wer.pth`, ep 273):
  `7629edc04b83407f765930a4d0ad202267b6f952324cd4b7065a0117b0732179`.
