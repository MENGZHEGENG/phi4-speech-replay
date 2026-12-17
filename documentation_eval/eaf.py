"""Read explicitly selected, time-aligned ELAN transcription tiers.

This adapter follows annotation references to their timed source parent.
It does not infer speaker independence, annotation conventions or consent.
By default it accepts the DoReCo ``tx`` and ``tx@`` tier convention only.
"""

import math
import xml.etree.ElementTree as ET
from .core import canonical_text


def read_transcription(xml_text, recording_key, tier_ids, audio_duration,
                       *, annotation_exclusions=None, return_audit=False,
                       allow_other_tiers=False):
    if (not isinstance(recording_key, str) or not recording_key
            or not isinstance(tier_ids, list) or not tier_ids
            or len(set(tier_ids)) != len(tier_ids)):
        raise ValueError('explicit recording and unique transcription tiers required')
    if not math.isfinite(audio_duration) or audio_duration <= 0:
        raise ValueError('audio duration must be finite and positive')
    root = ET.fromstring(xml_text)
    if root.tag != 'ANNOTATION_DOCUMENT':
        raise ValueError('not an ELAN annotation document')
    slots = {}
    for node in root.findall('./TIME_ORDER/TIME_SLOT'):
        key = node.get('TIME_SLOT_ID')
        if not key or key in slots:
            raise ValueError('missing or duplicate time slot identity')
        slots[key] = node.get('TIME_VALUE')
    tiers = {}
    for tier in root.findall('./TIER'):
        key = tier.get('TIER_ID')
        if not key or key in tiers:
            raise ValueError('missing or duplicate tier identity')
        tiers[key] = tier
    if set(tier_ids) - set(tiers):
        raise ValueError('requested transcription tier is absent')
    if (not allow_other_tiers
            and any(not (key == 'tx' or key.startswith('tx@')) for key in tier_ids)):
        raise ValueError('this DoReCo adapter accepts only explicit tx tiers')
    annotation_index = {}
    for tier in tiers.values():
        for wrapper in tier.findall('./ANNOTATION'):
            if len(wrapper) != 1:
                raise ValueError('annotation wrapper must contain exactly one annotation')
            annotation = wrapper[0]
            key = annotation.get('ANNOTATION_ID')
            if not key or key in annotation_index:
                raise ValueError('missing or duplicate annotation identity')
            annotation_index[key] = annotation

    def timed_parent(annotation):
        visited = set()
        while annotation.tag == 'REF_ANNOTATION':
            key = annotation.get('ANNOTATION_ID')
            if key in visited:
                raise ValueError('cyclic annotation timing reference')
            visited.add(key)
            parent = annotation.get('ANNOTATION_REF')
            if parent not in annotation_index:
                raise ValueError('annotation timing parent is missing')
            annotation = annotation_index[parent]
        if annotation.tag != 'ALIGNABLE_ANNOTATION':
            raise ValueError('annotation timing parent is not alignable')
        return annotation
    records, seen, explicit_exclusions, excluded_seen = [], set(), [], set()
    annotation_exclusions = annotation_exclusions or []
    excluded_by_id = {item['annotation_id']: item for item in annotation_exclusions}
    if len(excluded_by_id) != len(annotation_exclusions):
        raise ValueError('duplicate explicitly excluded annotation identity')
    for key in tier_ids:
        tier = tiers[key]
        wrappers = tier.findall('./ANNOTATION')
        if not wrappers:
            raise ValueError('requested transcription tier has no annotations')
        for wrapper in wrappers:
            annotation = wrapper[0]
            timing = timed_parent(annotation)
            identity = annotation.get('ANNOTATION_ID')
            if not identity or identity in seen:
                raise ValueError('missing or duplicate transcription annotation identity')
            seen.add(identity)
            try:
                start_ms = int(slots[timing.get('TIME_SLOT_REF1')])
                end_ms = int(slots[timing.get('TIME_SLOT_REF2')])
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError('missing or invalid transcription timestamps') from error
            start, end = start_ms / 1000.0, end_ms / 1000.0
            value = annotation.find('./ANNOTATION_VALUE')
            text = value.text if value is not None else None
            if not canonical_text(text):
                raise ValueError('empty transcription requires an explicit source disposition')
            if identity in excluded_by_id:
                disposition = excluded_by_id[identity]
                if (disposition.get('tier_id') != key
                        or disposition.get('start_ms') != start_ms
                        or disposition.get('end_ms') != end_ms
                        or end <= audio_duration):
                    raise ValueError('explicit annotation exclusion does not match source interval')
                excluded_seen.add(identity)
                explicit_exclusions.append({'id': recording_key + ':' + identity,
                    'tier': key, 'speaker_key': tier.get('PARTICIPANT'),
                    'start_ms': start_ms, 'end_ms': end_ms,
                    'source_duration_seconds': audio_duration,
                    'overrun_ms': round(end_ms - audio_duration * 1000, 6),
                    'reason': disposition['reason']})
                continue
            overrun = end - audio_duration
            rounding_clamp_ms = 0.0
            if overrun > 0:
                # ELAN stores whole-millisecond values while WAV duration is an
                # exact sample count. Admit only nearest-millisecond rounding.
                if overrun > 0.0005:
                    raise ValueError('transcription interval exceeds verified source duration by %.3f ms (%s:%s)' %
                                     (overrun * 1000, recording_key, identity))
                rounding_clamp_ms = overrun * 1000
                end = audio_duration
            if not 0 <= start < end <= audio_duration:
                raise ValueError('transcription interval exceeds verified source duration (%s:%s)' %
                                 (recording_key, identity))
            record = {'id': recording_key + ':' + identity,
                      'group': recording_key,
                      'speaker_key': tier.get('PARTICIPANT'), 'tier': key,
                      'start_seconds': start, 'end_seconds': end, 'text': text}
            if return_audit:
                record.update({'source_end_ms': end_ms,
                               'boundary_rounding_clamp_ms': rounding_clamp_ms})
            records.append(record)
    if excluded_seen != set(excluded_by_id):
        raise ValueError('an explicitly excluded source annotation was not found')
    return (records, explicit_exclusions) if return_audit else records
