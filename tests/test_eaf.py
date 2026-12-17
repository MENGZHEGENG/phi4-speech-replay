import unittest
from documentation_eval.eaf import read_transcription

SAMPLE = '''<ANNOTATION_DOCUMENT>
<HEADER><MEDIA_DESCRIPTOR MEDIA_URL="file:///source.wav" MIME_TYPE="audio/x-wav"/></HEADER>
<TIME_ORDER>
<TIME_SLOT TIME_SLOT_ID="ts1" TIME_VALUE="0"/>
<TIME_SLOT TIME_SLOT_ID="ts2" TIME_VALUE="1000"/>
<TIME_SLOT TIME_SLOT_ID="ts3" TIME_VALUE="2500"/>
</TIME_ORDER>
<TIER TIER_ID="tx@one" PARTICIPANT="one">
<ANNOTATION><ALIGNABLE_ANNOTATION ANNOTATION_ID="a1" TIME_SLOT_REF1="ts1" TIME_SLOT_REF2="ts2"><ANNOTATION_VALUE>Á a</ANNOTATION_VALUE></ALIGNABLE_ANNOTATION></ANNOTATION>
<ANNOTATION><ALIGNABLE_ANNOTATION ANNOTATION_ID="a2" TIME_SLOT_REF1="ts2" TIME_SLOT_REF2="ts3"><ANNOTATION_VALUE>&lt;&lt;fp&gt;&gt; B</ANNOTATION_VALUE></ALIGNABLE_ANNOTATION></ANNOTATION>
</TIER>
<TIER TIER_ID="ft@one"><ANNOTATION><REF_ANNOTATION ANNOTATION_ID="f1" ANNOTATION_REF="a1"><ANNOTATION_VALUE>Hidden reference translation</ANNOTATION_VALUE></REF_ANNOTATION></ANNOTATION></TIER>
</ANNOTATION_DOCUMENT>'''


class AnnotationTests(unittest.TestCase):
    # Catch wrong time units, reference-tier leakage and silent missing times.
    def test_actual_alignable_units_keep_times_and_documentary_text(self):
        records = read_transcription(SAMPLE, 'rec_a', ['tx@one'], 3.0)
        self.assertEqual(records[0], {'id':'rec_a:a1','group':'rec_a',
                                     'speaker_key':'one','tier':'tx@one',
                                     'start_seconds':0.0,'end_seconds':1.0,
                                     'text':'Á a'})
        self.assertEqual(records[1]['end_seconds'], 2.5)
        self.assertEqual(records[1]['text'], '<<fp>> B')
        self.assertNotIn('Hidden reference translation', str(records))

    def test_missing_requested_tier_stops_import(self):
        with self.assertRaises(ValueError):
            read_transcription(SAMPLE, 'rec_a', ['missing'], 3.0)

    def test_unaligned_translation_tier_is_not_speech(self):
        with self.assertRaises(ValueError):
            read_transcription(SAMPLE, 'rec_a', ['ft@one'], 3.0)

    def test_missing_timestamp_cannot_default_to_zero(self):
        broken = SAMPLE.replace('TIME_VALUE="1000"', '')
        with self.assertRaises(ValueError):
            read_transcription(broken, 'rec_a', ['tx@one'], 3.0)

    def test_segments_outside_real_audio_stop_import(self):
        with self.assertRaises(ValueError):
            read_transcription(SAMPLE, 'rec_a', ['tx@one'], 1.5)

    def test_empty_annotation_is_not_silently_removed(self):
        broken = SAMPLE.replace('Á a', ' ')
        with self.assertRaises(ValueError):
            read_transcription(broken, 'rec_a', ['tx@one'], 3.0)

    def test_duplicate_annotation_ids_stop_import(self):
        broken = SAMPLE.replace('ANNOTATION_ID="a2"', 'ANNOTATION_ID="a1"')
        with self.assertRaises(ValueError):
            read_transcription(broken, 'rec_a', ['tx@one'], 3.0)

    def test_nonfinite_audio_duration_stops_import(self):
        for duration in [float('nan'), float('inf'), -1.0]:
            with self.assertRaises(ValueError):
                read_transcription(SAMPLE, 'rec_a', ['tx@one'], duration)

    def test_documentary_tx_inherits_verified_parent_times(self):
        sample = '''<ANNOTATION_DOCUMENT><TIME_ORDER>
        <TIME_SLOT TIME_SLOT_ID="t1" TIME_VALUE="500"/>
        <TIME_SLOT TIME_SLOT_ID="t2" TIME_VALUE="1500"/>
        </TIME_ORDER><TIER TIER_ID="ref@one">
        <ANNOTATION><ALIGNABLE_ANNOTATION ANNOTATION_ID="parent" TIME_SLOT_REF1="t1" TIME_SLOT_REF2="t2"><ANNOTATION_VALUE>source identifier</ANNOTATION_VALUE></ALIGNABLE_ANNOTATION></ANNOTATION>
        </TIER><TIER TIER_ID="tx@one" PARTICIPANT="one" PARENT_REF="ref@one">
        <ANNOTATION><REF_ANNOTATION ANNOTATION_ID="tx1" ANNOTATION_REF="parent"><ANNOTATION_VALUE>Á a</ANNOTATION_VALUE></REF_ANNOTATION></ANNOTATION>
        </TIER></ANNOTATION_DOCUMENT>'''
        records = read_transcription(sample, 'rec_a', ['tx@one'], 2.0)
        self.assertEqual(records[0]['start_seconds'], 0.5)
        self.assertEqual(records[0]['end_seconds'], 1.5)
        self.assertEqual(records[0]['text'], 'Á a')
        self.assertNotIn('source identifier', str(records))

    def test_broken_and_cyclic_parent_links_stop_import(self):
        template = '''<ANNOTATION_DOCUMENT><TIME_ORDER/>
        <TIER TIER_ID="tx@one"><ANNOTATION><REF_ANNOTATION ANNOTATION_ID="a" ANNOTATION_REF="TARGET"><ANNOTATION_VALUE>a</ANNOTATION_VALUE></REF_ANNOTATION></ANNOTATION></TIER>
        </ANNOTATION_DOCUMENT>'''
        for target in ['absent', 'a']:
            with self.assertRaises(ValueError):
                read_transcription(template.replace('TARGET',target), 'rec_a', ['tx@one'], 2.0)


if __name__ == '__main__':
    unittest.main()
