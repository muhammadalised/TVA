# Tokenizer training evidence

`iam/iam_connectivity_v1.json.gz` is the compact DTLR export consumed by TVA's
handwriting tokenizer `.train()` methods. It includes only the pinned IAM
training split: 5,694 transcriptions, 160,536 non-whitespace pair observations,
and 1,259 aggregate connectivity score rows. No vocabulary has been selected
in this file, and no ED labels, images, or sensor recordings enter its export.

For each line, the export preserves original text offsets and within-image
component IDs for exact usable observations. Null component IDs are explicit
abstentions. This permits TVA to count longer spans sharing one component and
to recompute supported BPE merges as token segmentation changes.

The file is 859,995 bytes. Compressed SHA-256:
`815304d2591bc187a2eea7dd76593499905c11645c8b9a146e7f1699c0e636fa`.
Decompressed SHA-256:
`1b44fddd0fa76dbb4ed14517f4361c522a4415139d16307b3468e14d122b8d0c`.

`tva/handwriting_tokenizers.py` reads it: `read_bigram_scores()` for the
bigram scores and `read_connectivity_lines()` for the per-line evidence. Any
dataset can supply the same two structures. `tests/test_subword_tokenizers.py`
checks that the aggregate scores agree with the per-line evidence.

DTLR regenerates this evidence without importing TVA or fitting tokenizers:

```bash
python poc/scripts/export_iam_tokenizer_evidence.py \
  --iam-train-dir /home/artellisys/dtlr-output/iam-train-full \
  --output /home/artellisys/TVA/artifacts/evidence/iam/iam_connectivity_v1.json.gz
```

TVA training does not need a DTLR checkout or raw IAM image files. The
linguistic tokenizers read the IAM labels and selection inputs declared in the
ED notebook (`tva/dataset/iam.py`).

## German connectivity evidence (D026 / D027)

### ScaDS.AI automatic DTLR evidence (`scadsai/scadsai_connectivity_v1.json.gz`)

`scadsai/scadsai_connectivity_v1.json.gz` is the compact DTLR export for the
German construction track (`ScaDS.AI -> OnHW-Words500`), in the same
`scores` + `lines` + `edges` schema as `iam/iam_connectivity_v1.json.gz`. It
uses all 4,858 exact-dimension clean ScaDS.AI German prose lines (370 pages;
971 dimension-mismatched crops excluded deterministically), extracted with the
frozen IAM-finetuned DTLR checkpoint (`checkpoint1799.pth`, SHA-256
`d076f127...`) and unchanged `dominant-core-v3` ink connectivity: 172,077
non-whitespace pair observations (157,670 usable; 109,252 exact-aligned usable)
and 1,791 aggregate score rows (397 OnHW-alphabet letter pairs with
`n_exact_alignment >= 20`). No OnHW labels, images, or sensor recordings enter
its export.

The file is 614,458 bytes. Compressed SHA-256:
`eb2269f26058d4edf7d6660e533f9583445bb08d82ddca566236dd6823e4cdf2`.
Decompressed SHA-256:
`0ae2d487aadd913f177b4b0650cea75fa2f74335d31f8d3f6ff1e9f81f5e174f`.

DTLR regenerates this evidence via:

```bash
python poc/scripts/extract_scads_evidence.py \
  --output-dir /home/artellisys/dtlr-output/scadsai-v01-clean
```

### DHSD human-annotated validation and pilot evidence (`dhsd/dhsd_manual_joins_v1.json`)

`dhsd/dhsd_manual_joins_v1.json` (SHA-256
`51c0aad69c8fb0799beddad18f19b4fc693d6d6c0e596fc6f6f42894ef7fea59`) aggregates
2,781 manually annotated letter boundaries across 200 frozen DHSD training
images (27 writers). It powers the 75-class manual Bigram pilot on OnHW and
serves as the human ground-truth validation benchmark for zero-shot IAM DTLR +
`dominant-core-v3` on modern German (90.0% accuracy, κ = 0.7311 all usable;
90.39% accuracy, κ = 0.7475 exact-aligned ASCII).
