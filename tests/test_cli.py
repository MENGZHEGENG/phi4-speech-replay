"""Run the real CLI on tiny generated assets without model dependencies."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from test_corpus import CorpusFixture


class CliTests(CorpusFixture, unittest.TestCase):
    def call(self, *args):
        return subprocess.run([sys.executable, '-m', 'documentation_eval', *args],
                              capture_output=True, text=True)

    def test_cli_writes_source_bound_separate_split_views(self):
        sources = [self.source('one', 'A'), self.source('two', 'B'), self.source('three', 'C')]
        # Relative paths must resolve relative to the catalog, not worker cwd.
        for source in sources:
            source['audio'] = Path(source['audio']).name
            source['annotation'] = Path(source['annotation']).name
        catalog = self.root / 'catalog.json'
        catalog.write_text(json.dumps(sources))
        output = self.root / 'prepared'
        result = self.call('prepare', '--catalog', str(catalog), '--output', str(output),
                           '--max-seconds', '1', '--train-groups', '1', '--dev-groups', '1', '--seed', '5')
        self.assertEqual(result.returncode, 0, result.stderr)
        for name in ('train', 'dev', 'test'):
            rows = [json.loads(line) for line in (output / ('inputs_' + name + '.jsonl')).read_text().splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertNotIn('text', rows[0])
            self.assertNotIn('speaker_key', rows[0])
        receipt = json.loads((output / 'receipt.json').read_text())
        self.assertEqual(receipt['purpose'], 'source_preparation_only')
        self.assertFalse(receipt['model_execution_verified'])
        self.assertEqual(len(receipt['catalog_sha256']), 64)
        self.assertEqual(len(receipt['source_code_sha256']), 64)

    def test_cli_never_overwrites_prior_preparation(self):
        output = self.root / 'prepared'
        output.mkdir()
        sentinel = output / 'important.txt'
        sentinel.write_text('retain')
        catalog = self.root / 'catalog.json'
        catalog.write_text(json.dumps([self.source('one', 'A'), self.source('two', 'B'), self.source('three', 'C')]))
        result = self.call('prepare', '--catalog', str(catalog), '--output', str(output),
                           '--max-seconds', '1', '--train-groups', '1', '--dev-groups', '1', '--seed', '5')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('FileExistsError', result.stderr)
        self.assertEqual(sentinel.read_text(), 'retain')
        self.assertEqual(sorted(p.name for p in output.iterdir()), ['important.txt'])

    def test_cli_scores_paired_ids_and_binds_input_digests(self):
        data = {'reference': [{'id': 'a', 'group': 'A', 'text': 'á'}],
                'baseline': [{'id': 'a', 'text': 'a'}],
                'candidate': [{'id': 'a', 'text': 'á'}]}
        for name, rows in data.items():
            (self.root / (name + '.jsonl')).write_text('\n'.join(json.dumps(r) for r in rows))
        output = self.root / 'score.json'
        result = self.call('score', '--references', str(self.root / 'reference.jsonl'),
                           '--baseline', str(self.root / 'baseline.jsonl'),
                           '--candidate', str(self.root / 'candidate.jsonl'),
                           '--output', str(output), '--resamples', '100', '--seed', '7')
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(output.read_text())
        self.assertEqual(report['analysis']['point_estimates']['cer_difference_percent'], -100.0)
        self.assertFalse(report['model_execution_verified'])
        self.assertEqual(set(report['input_sha256']), {'references', 'baseline', 'candidate'})

    def test_prepare_cohort_writes_all_inputs_and_separate_references(self):
        one = self.source('one', 'A')
        two = self.source('two', 'B')
        for source, speaker in ((one, 'A'), (two, 'B')):
            path = Path(source['annotation'])
            path.write_text(path.read_text().replace('tx@', 'ASR@'), encoding='utf-8')
            source['transcription_tiers'] = ['ASR@' + speaker]
            source['audio'] = Path(source['audio']).name
            source['annotation'] = Path(source['annotation']).name
        catalog = self.root / 'catalog.json'
        catalog.write_text(json.dumps([one, two]), encoding='utf-8')
        output = self.root / 'cohort'
        result = self.call('prepare-cohort', '--catalog', str(catalog),
                           '--output', str(output), '--max-seconds', '1')
        self.assertEqual(result.returncode, 0, result.stderr)
        inputs = [json.loads(line) for line in (output / 'model_inputs.jsonl').read_text().splitlines()]
        references = [json.loads(line) for line in (output / 'references.jsonl').read_text().splitlines()]
        self.assertEqual(len(inputs), 2)
        self.assertEqual(len(references), 2)
        self.assertNotIn('text', inputs[0])
        self.assertEqual(sorted(row['text'].strip() for row in references), ['á, ...', 'á, ...'])
        self.assertFalse(any((output / name).exists()
                             for name in ('inputs_train.jsonl', 'inputs_dev.jsonl', 'inputs_test.jsonl')))
        receipt = json.loads((output / 'cohort_receipt.json').read_text())
        self.assertEqual(receipt['purpose'], 'cohort_preparation_only')
        self.assertFalse(receipt['model_execution_verified'])
        self.assertEqual(receipt['audit']['n_eligible'], 2)


if __name__ == '__main__':
    unittest.main()
