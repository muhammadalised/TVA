"""Size- and compression-matched ScaDS.AI v2 text-only bigram controls for OnHW recognition.

Exact German mirror of tva/drawn_bigram_tokenizers.py under D024 and D028.
Each control draws 145 letter bigrams (205 classes including blank, matching
onhw/handwriting/scadsai_bigram_v2) without replacement from the same 494
OnHW-alphabet ScaDS.AI v2 candidates (n_exact_alignment >= 20), weighted by
ScaDS.AI line text frequency count(p) ** alpha (Gumbel top-k). Per draw, alpha
on a 0.001 grid in [0, 2] minimizes |ScaDS.AI word chars/token - handwriting
partner|. Because non-letter characters never merge in letters-only bigrams,
matching word chars/token also matches full-line merge count and line
chars/token.

Each control is then built with TVA's letters-only BigramTokenizer on the 4,858
clean ScaDS.AI v2 prose lines with the drawn bigrams as allowed_pairs.
No OnHW labels or recognition results are read.
"""

import gzip
import json
from pathlib import Path
import re
import tempfile

from tva.compression_matched_tokenizers import ARTIFACT_ROOT
from tva.drawn_bigram_tokenizers import (
    ALPHAS,
    NUM_DRAWS,
    TOLERANCE,
    bigram_counts,
    characters_per_token,
    draw,
)
from tva.handwriting.common import (
    canonical_json_bytes,
    save_fold_tokenizers,
    save_frozen,
    sha256_bytes,
)
from tva.handwriting_tokenizers import MIN_COUNT
from tva.tokenizers import BigramTokenizer

ROOT = Path(__file__).resolve().parents[1]
SCADSAI_EVIDENCE = ROOT / 'artifacts/evidence/scadsai/scadsai_connectivity_v2.json.gz'
SCHEMA = 'tva.onhw-scadsai-v2-size-compression-matched-bigram.v1'
PARTNER = 'onhw/handwriting/scadsai_bigram_v2/0.json'
OUTPUT = 'onhw/linguistic/scadsai_bigram_v2_drawn'

ONHW_CATEGORIES = [
    '',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
    'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
    'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm',
    'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z',
    'Ä', 'Ö', 'Ü', 'ß', 'ä', 'ö', 'ü',
]
ONHW_ALPHABET = tuple(ch for ch in ONHW_CATEGORIES if ch != '')
_WORD_RE = re.compile(f"[{re.escape(''.join(ONHW_ALPHABET))}]+")


def _load_scadsai_evidence() -> dict:
    with gzip.open(SCADSAI_EVIDENCE, 'rt', encoding='utf-8') as handle:
        return json.load(handle)


def scadsai_training_lines() -> list[str]:
    """The 4,858 clean ScaDS.AI v2 prose lines in evidence order."""
    return [line['text'] for line in _load_scadsai_evidence()['lines']]


def scadsai_training_words(lines: list[str] | None = None) -> list[str]:
    """Contiguous OnHW-alphabet word spans extracted from the ScaDS.AI v2 lines."""
    if lines is None:
        lines = scadsai_training_lines()
    return [word for line in lines for word in _WORD_RE.findall(line)]


def candidate_pool() -> list[str]:
    """The OnHW-alphabet letter bigrams ranked by scadsai_bigram_v2, alphabetically."""
    allowed_chars = set(ONHW_ALPHABET)
    rows = _load_scadsai_evidence()['scores']
    return sorted(
        row['pair']
        for row in rows
        if row['pair'].isalpha()
        and set(row['pair']) <= allowed_chars
        and row['n_exact_alignment'] >= MIN_COUNT
    )


def handwriting_partner() -> list[str]:
    """The ScaDS.AI v2 handwriting bigram's bigrams, alphabetically."""
    vocab = json.loads((ARTIFACT_ROOT / PARTNER).read_text(encoding='utf-8'))['vocab']
    return sorted(token for token in vocab if len(token) == 2)


def write_scadsai_dataset(directory, lines: list[str]) -> Path:
    """Write a minimal TVA train.json holding the ScaDS.AI v2 construction lines."""
    path = Path(directory) / 'train.json'
    document = {'annotations': {'0': [{'label': text} for text in lines]}}
    path.write_text(json.dumps(document, ensure_ascii=False), encoding='utf-8')
    return path


def tva_bigram_files(dir_ds, bigrams: list[str]) -> dict[str, bytes]:
    """TVA's letters-only BigramTokenizer files with the given bigrams as allowed pairs."""
    size = len(ONHW_CATEGORIES) + len(bigrams)
    BigramTokenizer().train(
        str(dir_ds),
        ONHW_CATEGORIES,
        size,
        letters_only=True,
        allowed_pairs=set(bigrams),
        name='drawn',
    )
    directory = Path(dir_ds) / 'tokenizers' / 'drawn'
    return {path.name: path.read_bytes() for path in sorted(directory.glob('0.*'))}


def build_drawn_models(
    num_draws: int = NUM_DRAWS,
) -> tuple[list[tuple[dict[str, bytes], dict]], dict]:
    """Draw until num_draws are accepted; return each draw's tokenizer files, record, and summary."""
    lines = scadsai_training_lines()
    words = scadsai_training_words(lines)
    pool = candidate_pool()
    counts = bigram_counts(lines, pool)
    partner = handwriting_partner()
    target_words = characters_per_token(words, partner)
    target_lines = characters_per_token(lines, partner)

    accepted, rejected, seed = [], [], 0
    while len(accepted) < num_draws:
        result = draw(seed, words, pool, counts, len(partner), target_words)
        if abs(result['compression'] - target_words) <= TOLERANCE:
            result['line_compression'] = characters_per_token(lines, result['bigrams'])
            accepted.append(result)
        else:
            rejected.append({
                'seed': seed,
                'scadsai_word_characters_per_token': round(result['compression'], 6),
            })
        seed += 1

    rule = (
        f'{len(partner)} bigrams drawn without replacement from the ScaDS.AI v2 handwriting '
        f'bigram candidates (OnHW-alphabet letter bigrams with >= {MIN_COUNT} aligned ScaDS.AI '
        'observations), with probability proportional to ScaDS.AI unique-line count ** alpha '
        '(Gumbel top-k, random.Random(seed)); alpha on a 0.001 grid in [0, 2] minimizes '
        '|ScaDS.AI word characters per token - handwriting partner|; draws further than '
        f'{TOLERANCE} from the partner are skipped'
    )
    partner_record = {
        'path': PARTNER,
        'sha256': sha256_bytes((ARTIFACT_ROOT / PARTNER).read_bytes()),
        'scadsai_word_characters_per_token': round(target_words, 6),
        'scadsai_line_characters_per_token': round(target_lines, 6),
    }

    models = []
    for index, result in enumerate(accepted):
        with tempfile.TemporaryDirectory() as directory:
            write_scadsai_dataset(directory, lines)
            files = tva_bigram_files(directory, result['bigrams'])
        models.append((files, {
            'schema_version': SCHEMA,
            'draw': index,
            'seed': result['seed'],
            'alpha': result['alpha'],
            'subword_count': len(result['bigrams']),
            'handwriting_partner': partner_record,
            'selection': {
                'rule': rule,
                'candidate_count': len(pool),
                'scadsai_lines': len(lines),
                'scadsai_words': len(words),
                'scadsai_word_characters_per_token': round(result['compression'], 6),
                'scadsai_line_characters_per_token': round(result['line_compression'], 6),
                'shared_with_handwriting_partner': len(set(result['bigrams']) & set(partner)),
                'onhw_labels_read': False,
            },
        }))

    summary = {
        'schema_version': SCHEMA,
        'rule': rule,
        'evidence_sha256': sha256_bytes(SCADSAI_EVIDENCE.read_bytes()),
        'handwriting_partner': partner_record,
        'tolerance': TOLERANCE,
        'accepted_seeds': [r['seed'] for r in accepted],
        'rejected': rejected,
    }
    return models, summary


def build_fold_tokenizers(num_draws: int = NUM_DRAWS, num_folds: int = 5) -> Path:
    """Write draw<i>/0.json (and its record) for each draw, copied to every fold."""
    directory = ARTIFACT_ROOT / OUTPUT
    models, summary = build_drawn_models(num_draws)
    for index, (files, record) in enumerate(models):
        for name, content in files.items():
            save_frozen(directory / f'draw{index}' / name, content)
        save_frozen(directory / f'draw{index}' / 'selection.json', canonical_json_bytes(record))
        save_fold_tokenizers(directory / f'draw{index}', num_folds)
    save_frozen(directory / 'draws.json', canonical_json_bytes(summary))
    return directory
