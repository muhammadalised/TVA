# OnHW-Words500 DHSD Manual-Join Bigram Pilot (Fold 0)

Controlled fold-0 pilot comparing a handwriting-aware Bigram vocabulary derived
from DHSD Batches 1–3 manual join labels (200 images, 27 writers, 2,781
boundaries) against two matched 75-class linguistic Bigram baselines:
1. External DHSD-frequency linguistic Bigram (frozen DHSD train transcriptions,
   3,792 unique texts, zero OnHW label use).
2. In-domain OnHW-frequency linguistic Bigram (fold-0 training labels only,
   controlling for DHSD street-name skew).

All tokenizers have **75 output classes** (CTC blank + 59 OnHW characters +
15 bigrams), and all six configs match `B0` (`BLConv-B + BiLSTM-B + CTC`,
batch size 64, 300 epochs, seed 42, greedy `tokenizer: bigram`).

| Condition | Split | Config | Tokenizer directory |
| --- | --- | --- | --- |
| Handwriting Bigram (15 pairs) | WD/RH fold 0 | `bigram_handwriting_wd.yaml` | `artifacts/tokenizers/onhw/handwriting/dhsd_manual_bigram_v1` |
| Handwriting Bigram (15 pairs) | WI/RH fold 0 | `bigram_handwriting_wi.yaml` | `artifacts/tokenizers/onhw/handwriting/dhsd_manual_bigram_v1` |
| DHSD Linguistic Bigram (15 pairs) | WD/RH fold 0 | `bigram_linguistic_wd.yaml` | `artifacts/tokenizers/onhw/linguistic/dhsd_bigram_v1` |
| DHSD Linguistic Bigram (15 pairs) | WI/RH fold 0 | `bigram_linguistic_wi.yaml` | `artifacts/tokenizers/onhw/linguistic/dhsd_bigram_v1` |
| OnHW Linguistic Bigram (15 pairs) | WD/RH fold 0 | `bigram_onhw_linguistic_wd.yaml` | `artifacts/tokenizers/onhw/linguistic/onhw_wd_bigram_v1` |
| OnHW Linguistic Bigram (15 pairs) | WI/RH fold 0 | `bigram_onhw_linguistic_wi.yaml` | `artifacts/tokenizers/onhw/linguistic/onhw_wi_bigram_v1` |

## Launch commands

Run from the repository root in the `tva` environment with `MPLBACKEND=Agg`:

```bash
export PYTHONHASHSEED=42
export MPLBACKEND=Agg
python main.py --config configs/thesis/onhw/dhsd_manual_pilot/bigram_handwriting_wi.yaml
python main.py --config configs/thesis/onhw/dhsd_manual_pilot/bigram_linguistic_wi.yaml
python main.py --config configs/thesis/onhw/dhsd_manual_pilot/bigram_onhw_linguistic_wi.yaml
python main.py --config configs/thesis/onhw/dhsd_manual_pilot/bigram_handwriting_wd.yaml
python main.py --config configs/thesis/onhw/dhsd_manual_pilot/bigram_linguistic_wd.yaml
python main.py --config configs/thesis/onhw/dhsd_manual_pilot/bigram_onhw_linguistic_wd.yaml
```
