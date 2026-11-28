"""Tests for the document-disjoint data pipeline and evaluation windows."""

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'data'))
from prepare_documents import SEPARATOR, assign_split, iter_documents  # noqa: E402
from prepare_quality import (dedup_key, normalize_text,  # noqa: E402
                             quality_reasons)

try:
    from eval_stream import _document_ranges, _window_starts, _bounds_ranges  # noqa: E402
except ModuleNotFoundError as exc:  # torch absent in docs-only environments
    raise unittest.SkipTest('PyTorch is required for evaluation-window tests') from exc


class DocumentPipelineTest(unittest.TestCase):
    def test_iter_documents_survives_small_read_blocks(self):
        documents = [b'one', b'two two', b'', b'three three three']
        blob = SEPARATOR.join(documents)
        with tempfile.NamedTemporaryFile(delete=False, suffix='.txt') as handle:
            handle.write(blob)
            path = handle.name
        try:
            found = list(iter_documents(path, SEPARATOR, chunk=5))
        finally:
            os.unlink(path)
        self.assertEqual(found, documents)

    def test_split_is_deterministic_and_balanced(self):
        docs = [f'document-{i}'.encode() * 3 for i in range(2000)]
        first = [assign_split(d, seed=7, val_frac=0.1) for d in docs]
        second = [assign_split(d, seed=7, val_frac=0.1) for d in docs]
        self.assertEqual(first, second)
        self.assertNotEqual(first, [assign_split(d, seed=8, val_frac=0.1) for d in docs])
        fraction = sum(first) / len(first)
        self.assertLess(abs(fraction - 0.1), 0.03)

    def test_windows_stay_inside_documents(self):
        blob = (b'a' * 100 + SEPARATOR + b'b' * 50 + SEPARATOR + b'c' * 80)
        raw = np.frombuffer(blob, dtype=np.uint8)
        ranges = _document_ranges(raw)
        self.assertEqual([(e - s) for s, e in ranges], [100, 50, 80])

        block = 32
        starts = _window_starts(len(raw), block, 16, ranges)
        self.assertTrue(starts)
        for start in starts:
            end = start + block + 1
            self.assertTrue(any(s <= start and end <= e for s, e in ranges),
                            msg=f'window [{start},{end}) crosses a document')

    def test_plain_windows_cover_the_file(self):
        starts = _window_starts(1000, block=64, limit=10, ranges=None)
        self.assertEqual(len(starts), 10)
        self.assertGreaterEqual(min(starts), 0)
        self.assertLessEqual(max(starts) + 65, 1000)


class QualityPipelineTest(unittest.TestCase):
    @staticmethod
    def _args(**overrides):
        from types import SimpleNamespace
        base = dict(min_bytes=20, max_bytes=10_000, min_alpha=0.70,
                    max_nonascii=0.05, min_unique=0.30)
        base.update(overrides)
        return SimpleNamespace(**base)

    def test_normalize_text_is_canonical(self):
        self.assertEqual(normalize_text('a\r\nb\r\n\r\n\r\nc  '), 'a\nb\n\nc')

    def test_dedup_key_ignores_case_and_punctuation(self):
        self.assertEqual(dedup_key('The cat, sat!'), dedup_key('the   CAT sat'))

    def test_quality_reasons_flag_noise(self):
        args = self._args()
        self.assertIn('too_short', quality_reasons('short', args))
        self.assertIn('url_or_code', quality_reasons(
            'A long clean sentence. Visit https://example.com now.', args))
        self.assertIn('control_chars', quality_reasons(
            'A long clean sentence with a \x07 bell in it.', args))
        self.assertIn('repetitive', quality_reasons(
            'the cat the cat the cat the cat the cat the cat the cat', args))
        self.assertEqual(quality_reasons(
            'Once upon a time there was a small dog who liked to run.', args), [])

    def test_bounds_ranges_round_trip(self):
        array = np.asarray([[0, 10], [10, 30], [30, 31]], dtype=np.int64)
        with tempfile.NamedTemporaryFile(suffix='.npy', delete=False) as handle:
            np.save(handle.name, array)
            path = handle.name
        try:
            self.assertEqual(_bounds_ranges(path), [(0, 10), (10, 30), (30, 31)])
        finally:
            os.unlink(path)

    def test_end_to_end_builds_disjoint_documents(self):
        import subprocess
        docs = [b'Once upon a time there was a little cat who liked to play.',
                b'The dog ran fast and the dog was happy all day long.',
                b'Once upon a time there was a little cat who liked to play.',
                b'\xff\xfe invalid utf8 document that should be dropped entirely',
                b'hi']
        docs += [f'A short story about animal number {i} that sang a song in the morning.'.encode()
                 for i in range(20)]
        with tempfile.TemporaryDirectory() as tmp:
            corpus = os.path.join(tmp, 'corpus.txt')
            with open(corpus, 'wb') as handle:
                handle.write(SEPARATOR.join(docs))
            out = os.path.join(tmp, 'out')
            script = os.path.join(os.path.dirname(__file__), '..', 'data',
                                  'prepare_quality.py')
            result = subprocess.run(
                [sys.executable, script, '--input', corpus, '--out', out,
                 '--val_frac', '0.5', '--seed', '1', '--min-bytes', '20'],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertTrue(os.path.exists(os.path.join(out, 'quality_report.json')))
            train_bounds = np.load(os.path.join(out, 'bounds_train.npy'))
            val_bounds = np.load(os.path.join(out, 'bounds_val.npy'))
            self.assertGreater(len(train_bounds) + len(val_bounds), 0)
            self.assertGreater(len(train_bounds), 0)
            self.assertGreater(len(val_bounds), 0)
            with open(os.path.join(out, 'quality_report.json')) as handle:
                report = __import__('json').load(handle)
            # the duplicate and the invalid UTF-8 doc must be gone
            self.assertGreaterEqual(report['drop_reasons'].get('duplicate', 0), 1)
            self.assertEqual(report['drop_reasons'].get('invalid_utf8', 0), 1)


class PackedWindowTest(unittest.TestCase):
    def test_targets_crossing_a_document_boundary_are_masked(self):
        from packing import pack_windows
        data = np.frombuffer(b'aaaabbbbcccc', dtype=np.uint8)
        bounds = np.asarray([[0, 4], [4, 8], [8, 12]], dtype=np.int64)
        xs, ys = pack_windows(data, bounds, [0, 3, 7], block_size=5)

        self.assertEqual(xs[0].tolist(), [97, 97, 97, 97, 98])
        self.assertEqual(ys[0].tolist(), [97, 97, 97, -1, 98])

        self.assertEqual(xs[1].tolist(), [97, 98, 98, 98, 98])
        self.assertEqual(ys[1].tolist(), [-1, 98, 98, 98, -1])

        self.assertEqual(xs[2].tolist(), [98, 99, 99, 99, 0])
        self.assertEqual(ys[2].tolist(), [-1, 99, 99, 99, -1])

    def test_packed_windows_use_every_position(self):
        from packing import pack_windows
        data = np.arange(1, 101, dtype=np.uint8)
        bounds = np.asarray([[0, 10], [10, 20], [20, 100]], dtype=np.int64)
        xs, ys = pack_windows(data, bounds, [0, 10, 20, 90], block_size=9)
        self.assertEqual(xs.shape, (4, 9))
        self.assertTrue((xs > 0).all())
        # every row has at least one valid target unless it starts at EOF
        self.assertTrue((ys >= -1).all())

if __name__ == '__main__':
    unittest.main()
