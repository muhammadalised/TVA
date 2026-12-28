"""Regression checks for the size- and compression-matched ScaDS.AI v2 German bigram draws."""
from argparse import Namespace
import json
from pathlib import Path
import unittest

import yaml

from main import load_configured_tokenizer
from tests.hash_seed import call_with_hash_seed
from tva.compression_matched_tokenizers import ARTIFACT_ROOT, characters_per_token, greedy_bigram_split
from tva.drawn_bigram_tokenizers import characters_per_token as greedy_characters_per_token
from tva.handwriting.common import canonical_json_bytes
from tva.scadsai_drawn_bigram_tokenizers import (
    NUM_DRAWS,
    ONHW_ALPHABET,
    OUTPUT,
    PARTNER,
    TOLERANCE,
    candidate_pool,
    scadsai_training_lines,
    scadsai_training_words,
)
from tva.tokenizer_factory import get_tokenizer
from tva.tokenizers import BigramTokenizer
from train_cv import prepare_runs

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ARTIFACT_ROOT / OUTPUT


def load(key, path):
    tokenizer = get_tokenizer(key)
    tokenizer.load(str(path))
    return tokenizer


class ScaDSAIDrawnBigramTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lines = scadsai_training_lines()
        cls.words = scadsai_training_words(cls.lines)
        cls.partner = load('bigram', ARTIFACT_ROOT / PARTNER)
        cls.draws = [load('bigram', DIRECTORY / f'draw{d}' / '0.json') for d in range(NUM_DRAWS)]

    def test_frozen_files_are_reproduced_exactly(self):
        models, summary = call_with_hash_seed('tva.scadsai_drawn_bigram_tokenizers:build_drawn_models')
        self.assertEqual((DIRECTORY / 'draws.json').read_bytes(), canonical_json_bytes(summary))
        for index, (files, record) in enumerate(models):
            with self.subTest(draw=index):
                self.assertEqual(set(files), {'0.json', '0.scores.json'})
                self.assertEqual(json.loads((DIRECTORY / f'draw{index}' / 'selection.json').read_text()), record)
                for fold in range(5):
                    for name, content in files.items():
                        path = DIRECTORY / f'draw{index}' / name.replace('0.', f'{fold}.', 1)
                        self.assertEqual(path.read_bytes(), content)

    def test_built_like_the_handwriting_bigram(self):
        pool = set(candidate_pool())
        partner_bigrams = {t for t in self.partner.vocab if len(t) == 2}
        for index, tokenizer in enumerate(self.draws):
            with self.subTest(draw=index):
                self.assertIs(type(tokenizer), BigramTokenizer)
                self.assertEqual(tokenizer.size, self.partner.size)
                bigrams = [t for t in sorted(tokenizer.vocab, key=tokenizer.vocab.get) if len(t) == 2]
                self.assertEqual(len(bigrams), len(partner_bigrams))
                self.assertEqual(list(tokenizer.scores), bigrams)
                self.assertLessEqual(set(bigrams), pool)
                self.assertNotEqual(set(bigrams), partner_bigrams)
                self.assertEqual(
                    {t: i for t, i in tokenizer.vocab.items() if len(t) < 2},
                    {t: i for t, i in self.partner.vocab.items() if len(t) < 2},
                )
        self.assertEqual(len({tuple(sorted(t.vocab)) for t in self.draws}), NUM_DRAWS)

    def test_compression_matches_the_handwriting_partner_on_scadsai(self):
        target_words = characters_per_token(self.partner, self.words)
        partner_pieces = {t for t in self.partner.vocab if len(t) == 2}
        target_lines = greedy_characters_per_token(self.lines, partner_pieces)
        for index, tokenizer in enumerate(self.draws):
            with self.subTest(draw=index):
                self.assertAlmostEqual(characters_per_token(tokenizer, self.words), target_words, delta=TOLERANCE)
                pieces = {t for t in tokenizer.vocab if len(t) == 2}
                self.assertAlmostEqual(greedy_characters_per_token(self.lines, pieces), target_lines, delta=TOLERANCE)

    def test_encodes_with_greedy_tva_splitting_and_round_trips(self):
        for tokenizer in self.draws:
            pieces = {t for t in tokenizer.vocab if len(t) == 2}
            for word in self.words[:400]:
                self.assertEqual(
                    [tokenizer.idx_token[i] for i in tokenizer.encode(word)],
                    greedy_bigram_split(word, pieces),
                )
            for text in ['', ''.join(ONHW_ALPHABET), 'Straße', 'Übung', 'Öffentlichkeit', 'Änderung']:
                ids = tokenizer.encode(text)
                self.assertNotIn(0, ids)
                self.assertEqual(tokenizer.decode(ids), text)

    def test_configs_load_the_draws_and_prepare_cv(self):
        for index in range(NUM_DRAWS):
            for split in ('wd', 'wi'):
                with self.subTest(draw=index, split=split):
                    path = (
                        ROOT
                        / 'configs/thesis/onhw/scadsai_v2_drawn_bigram'
                        / f'bigram_linguistic_drawn{index}_{split}.yaml'
                    )
                    config = yaml.safe_load(path.read_text(encoding='utf-8'))
                    self.assertEqual(config['tokenizer'], 'bigram')
                    self.assertEqual(config['size_batch'], 64)
                    self.assertEqual(config['num_worker'], 8)
                    self.assertEqual(config['idx_fold'], -1)
                    fold0 = dict(config, idx_fold=0)
                    tokenizer = load_configured_tokenizer(Namespace(**fold0))
                    self.assertEqual(tokenizer.vocab, self.draws[index].vocab)
                    if (ROOT / config['dir_dataset'] / 'train.json').is_file():
                        runs = prepare_runs(config)
                        self.assertEqual([r['idx_fold'] for r in runs], [0, 1, 2, 3, 4])


if __name__ == '__main__':
    unittest.main()
