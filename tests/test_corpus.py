"""Real WAV/ELAN boundary tests; fixtures are generated, not corpus data."""

import copy
import tempfile
import unittest
import wave
from pathlib import Path
from documentation_eval import corpus


def eaf(media, speaker='A', text='á, ...', start=0, end=500):
    return f'''<ANNOTATION_DOCUMENT><HEADER><MEDIA_DESCRIPTOR
        MEDIA_URL="{media}" MIME_TYPE="audio/x-wav"/></HEADER>
        <TIME_ORDER><TIME_SLOT TIME_SLOT_ID="t0" TIME_VALUE="{start}"/>
        <TIME_SLOT TIME_SLOT_ID="t1" TIME_VALUE="{end}"/></TIME_ORDER>
        <TIER TIER_ID="tx@{speaker}" PARTICIPANT="{speaker}">
        <ANNOTATION><ALIGNABLE_ANNOTATION ANNOTATION_ID="a0"
        TIME_SLOT_REF1="t0" TIME_SLOT_REF2="t1"><ANNOTATION_VALUE>{text}
        </ANNOTATION_VALUE></ALIGNABLE_ANNOTATION></ANNOTATION></TIER>
        </ANNOTATION_DOCUMENT>'''


class CorpusFixture:
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def source(self, name, speaker='A', text='á, ...', start=0, end=500):
        wav = self.root / (name + '.wav')
        with wave.open(str(wav), 'wb') as w:
            w.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            w.writeframes(sum(name.encode()).to_bytes(2, 'little') * 16000)
        annotation = self.root / (name + '.eaf')
        annotation.write_text(eaf(wav.name, speaker, text, start, end), encoding='utf-8')
        return {'recording': name, 'annotation': str(annotation), 'audio': str(wav)}


class CorpusTests(CorpusFixture, unittest.TestCase):

    def test_reference_text_is_absent_from_model_inputs(self):
        source = self.source('one')
        prepared = corpus.prepare_sources([source], max_seconds=1)
        self.assertEqual(prepared['references'][0]['text'].strip(), 'á, ...')
        self.assertEqual(prepared['inputs'][0]['end_frame'], 8000)
        self.assertEqual(prepared['inputs'][0]['start_frame'], 0)
        self.assertEqual(set(prepared['inputs'][0]),
                         {'id', 'group', 'recording', 'audio', 'audio_sha256',
                          'sample_rate', 'channels', 'sample_width',
                          'start_frame', 'end_frame'})
        self.assertEqual(prepared['audit']['n_annotations'], 1)
        self.assertEqual(prepared['audit']['n_eligible'], 1)

    def test_explicit_archive_tier_can_be_selected_without_inferring_its_role(self):
        source = self.source('one')
        annotation = Path(source['annotation'])
        annotation.write_text(annotation.read_text().replace('tx@A', 'ASR'),
                              encoding='utf-8')
        source['transcription_tiers'] = ['ASR']
        try:
            prepared = corpus.prepare_sources([source], max_seconds=1)
        except ValueError as error:
            self.fail(f'explicitly selected aligned tier was rejected: {error}')
        self.assertEqual(prepared['audit']['n_eligible'], 1)
        self.assertEqual(prepared['references'][0]['text'].strip(), 'á, ...')
        self.assertEqual(prepared['sources'][0]['transcription_tiers'], ['ASR'])

    def test_wrong_media_cannot_be_paired_by_similar_filename(self):
        source = self.source('one')
        Path(source['annotation']).write_text(eaf('other.wav'), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'media identity'):
            corpus.prepare_sources([source], max_seconds=1)

    def test_explicit_annotation_media_alias_pairs_the_official_audio(self):
        source = self.source('prefix_llijchu_II1_00-16')
        alias = 'llijchu_II1_00-16.wav'
        Path(source['annotation']).write_text(eaf(alias), encoding='utf-8')
        source['annotation_media_filename'] = alias
        prepared = corpus.prepare_sources([source], max_seconds=1)
        self.assertEqual(prepared['audit']['n_recordings'], 1)
        self.assertEqual(prepared['audit']['source_audio_verified'], True)
        self.assertEqual(prepared['sources'][0]['audio'], str(Path(source['audio']).resolve()))

    def test_path_media_alias_is_rejected_even_when_basename_matches_audio(self):
        source = self.source('one')
        alias = '../one.wav'
        Path(source['annotation']).write_text(eaf(alias), encoding='utf-8')
        source['annotation_media_filename'] = alias
        with self.assertRaisesRegex(ValueError, 'annotation media filename alias'):
            corpus.prepare_sources([source], max_seconds=1)

    def test_audio_duration_stops_out_of_bounds_annotation(self):
        with self.assertRaisesRegex(ValueError, 'duration'):
            corpus.prepare_sources([self.source('one', end=1100)], max_seconds=2)

    def test_long_unit_has_explicit_exclusion_not_silent_truncation(self):
        sources = [self.source('one', end=900), self.source('two', speaker='B')]
        prepared = corpus.prepare_sources(sources, max_seconds=0.6)
        self.assertEqual(prepared['audit']['n_annotations'], 2)
        self.assertEqual(prepared['audit']['n_eligible'], 1)
        self.assertEqual(prepared['exclusions'][0]['reason'], 'duration_above_limit')
        self.assertEqual(prepared['exclusions'][0]['id'], 'one:a0')

    def test_shared_speaker_is_one_independent_group(self):
        sources = [self.source('one', 'A'), self.source('two', 'A'),
                   self.source('three', 'B'), self.source('four', 'C')]
        prepared = corpus.prepare_sources(sources, max_seconds=1)
        by_recording = {r['recording']: r['group'] for r in prepared['inputs']}
        self.assertEqual(by_recording['one'], by_recording['two'])
        self.assertNotEqual(by_recording['two'], by_recording['three'])
        assignment = corpus.assign_splits(prepared, train_groups=1, dev_groups=1, seed=5)
        self.assertEqual(assignment['one'], assignment['two'])
        self.assertEqual(set(assignment.values()), {'train', 'dev', 'test'})

    def test_missing_speaker_does_not_earn_speaker_independence(self):
        source = self.source('one')
        p = Path(source['annotation'])
        p.write_text(p.read_text().replace('PARTICIPANT="A"', ''), encoding='utf-8')
        prepared = corpus.prepare_sources([source], max_seconds=1)
        self.assertFalse(prepared['audit']['speaker_identity_complete'])
        self.assertEqual(prepared['audit']['independent_unit'], 'recording')

    def test_duplicate_source_identity_and_audio_copy_stop_import(self):
        one = self.source('one')
        with self.assertRaisesRegex(ValueError, 'recording'):
            corpus.prepare_sources([one, copy.deepcopy(one)], max_seconds=1)
        two = self.source('two', 'B')
        two['audio'] = one['audio']
        with self.assertRaisesRegex(ValueError, 'audio path'):
            corpus.prepare_sources([one, two], max_seconds=1)

    def test_identical_audio_bytes_cannot_cross_source_identities(self):
        one, two = self.source('one'), self.source('two', 'B')
        Path(two['audio']).write_bytes(Path(one['audio']).read_bytes())
        with self.assertRaisesRegex(ValueError, 'duplicate audio content'):
            corpus.prepare_sources([one, two], max_seconds=1)

    def test_overlap_excludes_both_units(self):
        source = self.source('one')
        p = Path(source['annotation'])
        xml = p.read_text()
        tier = xml[xml.index('<TIER'):xml.index('</TIER>') + len('</TIER>')]
        tier = tier.replace('tx@A', 'tx@B').replace('PARTICIPANT="A"',
                                                 'PARTICIPANT="B"').replace('a0', 'a1')
        xml = xml.replace('</ANNOTATION_DOCUMENT>', tier + '</ANNOTATION_DOCUMENT>')
        p.write_text(xml, encoding='utf-8')
        prepared = corpus.prepare_sources([source], max_seconds=1)
        self.assertEqual(prepared['inputs'], [])
        self.assertEqual(len(prepared['exclusions']), 2)
        self.assertEqual({x['reason'] for x in prepared['exclusions']}, {'overlap'})

    def test_shared_interviewer_connects_recordings_transitively(self):
        one, two, three = self.source('one', 'A'), self.source('two', 'B'), self.source('three', 'C')
        p = Path(one['annotation'])
        xml = p.read_text()
        tier = xml[xml.index('<TIER'):xml.index('</TIER>') + len('</TIER>')]
        tier = tier.replace('tx@A', 'tx@B').replace('PARTICIPANT="A"',
                                                 'PARTICIPANT="B"').replace('a0', 'a1')
        p.write_text(xml.replace('</ANNOTATION_DOCUMENT>', tier + '</ANNOTATION_DOCUMENT>'))
        # A+B in the first recording joins B in the second even when the
        # two overlapping first-recording units become exclusions.
        prepared = corpus.prepare_sources([one, two, three], max_seconds=1)
        self.assertEqual(prepared['recording_groups']['one'], prepared['recording_groups']['two'])
        self.assertNotEqual(prepared['recording_groups']['two'], prepared['recording_groups']['three'])

    def test_truncated_pcm_payload_cannot_pass_header_validation(self):
        source = self.source('one')
        wav = Path(source['audio'])
        wav.write_bytes(wav.read_bytes()[:-2])
        with self.assertRaisesRegex(ValueError, 'payload'):
            corpus.prepare_sources([source], max_seconds=1)

    def test_split_needs_a_nonempty_held_out_group(self):
        prepared = corpus.prepare_sources([self.source('one', 'A'),
                                           self.source('two', 'B')], max_seconds=1)
        with self.assertRaisesRegex(ValueError, 'held.out'):
            corpus.assign_splits(prepared, train_groups=1, dev_groups=1, seed=5)

    def test_invalid_limit_stops_before_opening_source(self):
        with self.assertRaisesRegex(ValueError, 'max_seconds'):
            corpus.prepare_sources([], max_seconds=float('nan'))


if __name__ == '__main__':
    unittest.main()
