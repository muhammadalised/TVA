"""Shared helpers for the German OnHW-Words500 analysis notebooks.

Loads prepared OnHW labels, saved recognition runs and their frozen tokenizers,
and runs inference or saved-prediction diagnostics. Nothing here trains a model
or fits a tokenizer.
"""

from argparse import Namespace
import json
import os
from pathlib import Path

import Levenshtein
import jiwer
import torch
import yaml

from tva.dataset import HRDataset
from tva.ed_analysis import (  # noqa: F401  (re-exported for notebooks)
    _repo_path,
    collapse,
    js_divergence,
    predict_frames,
    saved_predictions,
    show,
    show_table,
    token_counts,
)
from tva.model import BaseModel
from tva.tokenizer_factory import get_tokenizer, resolve_tokenizer_path

REPO_ROOT = Path(__file__).resolve().parents[1]
GERMAN_SPECIAL_CHARS = ('ä', 'ö', 'ü', 'Ä', 'Ö', 'Ü', 'ß')


def _root(variable: str, default: str) -> Path:
    path = Path(os.environ.get(variable, default)).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


DATA_ROOT = _root('TVA_ONHW_DATA_ROOT', 'data/tva')
RESULTS_ROOT = _root('TVA_ONHW_RESULTS_DIR', 'results/thesis/onhw')
BASELINES_ROOT = _root('TVA_ONHW_BASELINES_DIR', 'results/thesis/baselines')

# Readable condition name -> (root_kind, relative directory template).
# Main track is ScaDS.AI v2 (D028, K=145 allowed pairs from German-finetuned DTLR);
# v1 is the zero-shot IAM DTLR reference (D027, K=85).
CONDITIONS = {
    'character': ('baselines', 'B0_char_{split}_rh_cv_workstation'),
    'handwriting_bigram_v2': ('onhw', 'scadsai_v2/handwriting_bigram_v2_{split}'),
    'linguistic_bigram_v2': ('onhw', 'scadsai_v2/linguistic_bigram_v2_{split}'),
    'handwriting_bpe_v2': ('onhw', 'scadsai_v2/handwriting_bpe_v2_{split}'),
    'linguistic_bpe_v2': ('onhw', 'scadsai_v2/linguistic_bpe_v2_{split}'),
    'handwriting_unigram_v2': ('onhw', 'scadsai_v2/handwriting_unigram_v2_{split}'),
    'linguistic_unigram_v2': ('onhw', 'scadsai_v2/linguistic_unigram_v2_{split}'),
    'handwriting_bigram_v1': ('onhw', 'scadsai_v1/handwriting_bigram_v1_{split}'),
    'linguistic_bigram_v1': ('onhw', 'scadsai_v1/linguistic_bigram_v1_{split}'),
    'handwriting_bpe_v1': ('onhw', 'scadsai_v1/handwriting_bpe_v1_{split}'),
    'linguistic_bpe_v1': ('onhw', 'scadsai_v1/linguistic_bpe_v1_{split}'),
    'handwriting_unigram_v1': ('onhw', 'scadsai_v1/handwriting_unigram_v1_{split}'),
    'linguistic_unigram_v1': ('onhw', 'scadsai_v1/linguistic_unigram_v1_{split}'),
}

TOKENIZERS = {
    'character': ('char', 'data/tva/onhw_words500_wd_word_rh/tokenizers/char/0.json'),
    'handwriting_bigram_v2': ('bigram', 'artifacts/tokenizers/onhw/handwriting/scadsai_bigram_v2/0.json'),
    'linguistic_bigram_v2': ('bigram', 'artifacts/tokenizers/onhw/linguistic/scadsai_bigram_v2/0.json'),
    'handwriting_bpe_v2': ('bpe', 'artifacts/tokenizers/onhw/handwriting/scadsai_bpe_v2/0.json'),
    'linguistic_bpe_v2': ('bpe', 'artifacts/tokenizers/onhw/linguistic/scadsai_bpe_v2/0.json'),
    'handwriting_unigram_v2': ('unigram', 'artifacts/tokenizers/onhw/handwriting/scadsai_unigram_v2/0.json'),
    'linguistic_unigram_v2': ('unigram', 'artifacts/tokenizers/onhw/linguistic/scadsai_unigram_v2/0.json'),
    'handwriting_bigram_v1': ('bigram', 'artifacts/tokenizers/onhw/handwriting/scadsai_bigram_v1/0.json'),
    'linguistic_bigram_v1': ('bigram', 'artifacts/tokenizers/onhw/linguistic/scadsai_bigram_v1/0.json'),
    'handwriting_bpe_v1': ('bpe', 'artifacts/tokenizers/onhw/handwriting/scadsai_bpe_v1/0.json'),
    'linguistic_bpe_v1': ('bpe', 'artifacts/tokenizers/onhw/linguistic/scadsai_bpe_v1/0.json'),
    'handwriting_unigram_v1': ('unigram', 'artifacts/tokenizers/onhw/handwriting/scadsai_unigram_v1/0.json'),
    'linguistic_unigram_v1': ('unigram', 'artifacts/tokenizers/onhw/linguistic/scadsai_unigram_v1/0.json'),
}


def run_dir(condition: str, split: str, fold: int) -> Path:
    """Return the saved run directory for an OnHW condition, split and fold."""
    root_kind, template = CONDITIONS[condition]
    base = BASELINES_ROOT if root_kind == 'baselines' else RESULTS_ROOT
    return base / template.format(split=split) / str(fold)


def load_tokenizer(condition: str, fold: int = 0):
    """Load a frozen OnHW tokenizer by condition name."""
    key, path = TOKENIZERS[condition]
    tokenizer = get_tokenizer(key)
    tokenizer.load(resolve_tokenizer_path(str(REPO_ROOT / path), fold))
    return tokenizer


def load_records(split: str, fold: int, part: str) -> list[dict]:
    """Return one fold's 'train' or 'val' annotations from prepared OnHW RH."""
    path = DATA_ROOT / f'onhw_words500_{split}_word_rh' / f'{part}.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing prepared OnHW file {path}. See docs/SETUP.md.')
    return json.loads(path.read_text())['annotations'][str(fold)]


def load_run(
    condition: str,
    split: str,
    fold: int,
    checkpoint: str = 'best_cer.pth',
    device: str = 'cpu',
) -> dict:
    """Load a saved OnHW recognizer, its tokenizer and its validation dataset."""
    from main import load_configured_tokenizer

    directory = run_dir(condition, split, fold)
    configs = sorted(directory.glob('train_[0-9]*.yaml'))
    if not configs:
        raise FileNotFoundError(
            f'No saved run for {condition} {split.upper()} fold {fold}: {directory}'
        )
    config = yaml.safe_load(configs[-1].read_text())
    config['dir_tokenizer'] = _repo_path(config.get('dir_tokenizer'))
    tokenizer = load_configured_tokenizer(Namespace(**config))

    state = torch.load(
        directory / 'checkpoints' / checkpoint, map_location='cpu', weights_only=False
    )
    model = BaseModel(
        config['arch_en'],
        config['arch_de'],
        config['num_channel'],
        tokenizer.size,
        config['len_seq'],
    )
    model.load_state_dict(state['model'])
    model.to(device).eval()

    val_path = DATA_ROOT / f'onhw_words500_{split}_word_rh' / 'val.json'
    dataset = HRDataset(
        str(val_path), tokenizer, model.ratio_ds, fold, len_seq=config['len_seq']
    )
    return {
        'condition': condition,
        'split': split,
        'fold': fold,
        'run_dir': directory,
        'config': config,
        'tokenizer': tokenizer,
        'model': model,
        'epoch': state['epoch'],
        'checkpoint': checkpoint,
        'dataset': dataset,
        'device': device,
    }


def saved_scores(condition: str, split: str, fold: int) -> dict | None:
    """Validation CER/WER saved during training at the lowest-CER epoch (tie: earliest)."""
    directory = run_dir(condition, split, fold)
    files = sorted(directory.glob('train_[0-9]*.json'))
    if not files:
        return None
    metrics = json.loads(files[-1].read_text())
    epochs = {
        int(e): m['evaluation']
        for e, m in metrics.items()
        if e.isdigit() and 'evaluation' in m
    }
    if not epochs:
        return None
    epoch = min(epochs, key=lambda e: (epochs[e]['character_error_rate'], e))
    return {
        'epoch': epoch,
        'epochs': len(epochs),
        'cer': epochs[epoch]['character_error_rate'],
        'wer': epochs[epoch]['word_error_rate'],
    }


def saved_epoch_predictions(condition: str, split: str, fold: int, epoch: int | None = None) -> tuple[int, list[str]] | None:
    """Return (epoch, predictions) from saved train_preds_*.json without running the model."""
    directory = run_dir(condition, split, fold)
    if epoch is None:
        scores = saved_scores(condition, split, fold)
        if scores is None:
            return None
        epoch = scores['epoch']
    for path in sorted(directory.glob('train_preds_*.json'), reverse=True):
        predictions = json.loads(path.read_text())
        if str(epoch) in predictions:
            return epoch, predictions[str(epoch)]
    return None


def word_error_stats(references: list[str], predictions: list[str]) -> dict:
    """Summarize CER, WER and Levenshtein edit-distance severity per word."""
    total = len(references)
    distances = [Levenshtein.distance(ref, pred) for ref, pred in zip(references, predictions)]
    wrong = [d for d in distances if d > 0]
    buckets = {
        '0': sum(d == 0 for d in distances),
        '1': sum(d == 1 for d in distances),
        '2': sum(d == 2 for d in distances),
        '3+': sum(d >= 3 for d in distances),
    }
    return {
        'samples': total,
        'cer': jiwer.cer(references, predictions) if total else float('nan'),
        'wer': jiwer.wer(references, predictions) if total else float('nan'),
        'exact_words': buckets['0'],
        'wrong_words': len(wrong),
        'edits_per_wrong_word': (sum(wrong) / len(wrong)) if wrong else 0.0,
        'buckets': buckets,
    }


def special_char_recall(
    references: list[str],
    predictions: list[str],
    chars: tuple[str, ...] = GERMAN_SPECIAL_CHARS,
) -> dict[str, dict[str, int]]:
    """Count exact aligned matches of each German special character in predictions."""
    counts = {ch: {'reference': 0, 'matched': 0} for ch in chars}
    target = set(chars)
    for ref, pred in zip(references, predictions):
        for ch in ref:
            if ch in target:
                counts[ch]['reference'] += 1
        for tag, i1, i2, j1, _ in Levenshtein.opcodes(ref, pred):
            if tag == 'equal':
                for ch in ref[i1:i2]:
                    if ch in target:
                        counts[ch]['matched'] += 1
    return counts


def non_blank_tokens(tokenizer) -> list[str]:
    """Return every non-blank token string in a loaded TVA tokenizer."""
    return [tokenizer.decode([idx]) for idx in range(1, tokenizer.size)]
