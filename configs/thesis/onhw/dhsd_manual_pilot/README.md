# OnHW-Words500 DHSD Manual-Join Bigram Pilot (Fold 0)

Controlled fold-0 pilot comparing a handwriting-aware Bigram vocabulary derived
from DHSD Batches 1–3 manual join labels (200 images, 27 writers, 2,781
boundaries) against a matched linguistic Bigram vocabulary trained on the
frozen DHSD training transcriptions (4,354 rows / 3,792 unique texts).

Both tokenizers have **75 output classes** (CTC blank + 59 OnHW characters +
15 bigrams), zero OnHW label usage during construction, and nearly matched
OnHW compression (~1.16–1.17 chars/token). All four configs match `B0`
(`BLConv-B + BiLSTM-B + CTC`, batch size 64, 300 epochs, seed 42).

| Condition | Split | Config | Tokenizer directory |
| --- | --- | --- | --- |
| Handwriting Bigram (15 pairs) | WD/RH fold 0 | `bigram_handwriting_wd.yaml` | `artifacts/tokenizers/onhw/handwriting/dhsd_manual_bigram_v1` |
| Handwriting Bigram (15 pairs) | WI/RH fold 0 | `bigram_handwriting_wi.yaml` | `artifacts/tokenizers/onhw/handwriting/dhsd_manual_bigram_v1` |
| Linguistic Bigram (15 pairs) | WD/RH fold 0 | `bigram_linguistic_wd.yaml` | `artifacts/tokenizers/onhw/linguistic/dhsd_bigram_v1` |
| Linguistic Bigram (15 pairs) | WI/RH fold 0 | `bigram_linguistic_wi.yaml` | `artifacts/tokenizers/onhw/linguistic/dhsd_bigram_v1` |

## Launch commands

Run one condition at a time from the repository root in the `tva` environment:

```bash
export PYTHONHASHSEED=42
python main.py --config configs/thesis/onhw/dhsd_manual_pilot/bigram_handwriting_wi.yaml
python main.py --config configs/thesis/onhw/dhsd_manual_pilot/bigram_linguistic_wi.yaml
python main.py --config configs/thesis/onhw/dhsd_manual_pilot/bigram_handwriting_wd.yaml
python main.py --config configs/thesis/onhw/dhsd_manual_pilot/bigram_linguistic_wd.yaml
```

For an optional DP segmentation ablation (`D025`), copy the config with
`tokenizer: bigram_dp` and a distinct `dir_work`; both tokenizer directories
include `0.scores.json`.
