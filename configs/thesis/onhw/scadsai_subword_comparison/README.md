# OnHW-Words500 ScaDS.AI Subword Comparison (Fold 0)

Twelve B0-matched OnHW-Words500 right-handed fold-0 recognition configs
(`BLConv-B + BiLSTM-B + CTC`, raw 13-channel IMU, `size_batch: 64`, 300 epochs,
seed 42) comparing automatic ScaDS.AI handwriting-aware tokenizers against
matched letters-only ScaDS.AI linguistic tokenizers across Bigram, BPE, and
Unigram on both WI and WD splits.

## Frozen inputs

- Connectivity evidence: `artifacts/evidence/scadsai/scadsai_connectivity_v1.json.gz`
  (4,858 clean exact-dimension ScaDS.AI German prose lines, zero-shot IAM DTLR
  `checkpoint1799.pth` + frozen `dominant-core-v3`, validated at 90.0% accuracy /
  κ=0.73–0.75 on 2,781 DHSD human manual boundaries).
- Selection rule: `min_count = 20`, `exact_alignment_connected_rate >= 0.40`
  (85 allowed OnHW-alphabet letter pairs; zero OnHW label use).
- Output classes:
  - **Bigram:** 145 classes (60 base + 85 bigrams), greedy default (`bigram`).
  - **BPE:** 145 classes (60 base + 85 subwords).
  - **Unigram:** 96 classes (60 base + 36 subwords; Linguistic Unigram is
    size-matched to the exact 96-class size reached by Handwriting Unigram).

## Run commands

```bash
export PYTHONHASHSEED=42
export MPLBACKEND=Agg
# Bigram (WI & WD)
python main.py --config configs/thesis/onhw/scadsai_subword_comparison/bigram_handwriting_wi.yaml
python main.py --config configs/thesis/onhw/scadsai_subword_comparison/bigram_linguistic_wi.yaml
python main.py --config configs/thesis/onhw/scadsai_subword_comparison/bigram_handwriting_wd.yaml
python main.py --config configs/thesis/onhw/scadsai_subword_comparison/bigram_linguistic_wd.yaml
# BPE (WI & WD)
python main.py --config configs/thesis/onhw/scadsai_subword_comparison/bpe_handwriting_wi.yaml
python main.py --config configs/thesis/onhw/scadsai_subword_comparison/bpe_linguistic_wi.yaml
python main.py --config configs/thesis/onhw/scadsai_subword_comparison/bpe_handwriting_wd.yaml
python main.py --config configs/thesis/onhw/scadsai_subword_comparison/bpe_linguistic_wd.yaml
# Unigram (WI & WD)
python main.py --config configs/thesis/onhw/scadsai_subword_comparison/unigram_handwriting_wi.yaml
python main.py --config configs/thesis/onhw/scadsai_subword_comparison/unigram_linguistic_wi.yaml
python main.py --config configs/thesis/onhw/scadsai_subword_comparison/unigram_handwriting_wd.yaml
python main.py --config configs/thesis/onhw/scadsai_subword_comparison/unigram_linguistic_wd.yaml
```
