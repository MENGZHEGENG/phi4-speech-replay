"""Audit explicitly paired PCM WAV and ELAN files before model inference.

Use only source files covered by the required permissions. No downloads or model calls occur.
The returned references and private speaker mapping must never be model inputs.
"""

import hashlib
import math
from pathlib import Path
import random
from urllib.parse import unquote, urlparse
import wave
import xml.etree.ElementTree as ET

from .eaf import read_transcription


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def wav_info(path):
    """Validate the PCM payload, not only the header's promised frame count."""
    with wave.open(str(path), 'rb') as stream:
        channels, width, rate, frames, compression, _ = stream.getparams()
        if compression != 'NONE' or width not in (1, 2, 3, 4):
            raise ValueError('only uncompressed integer PCM WAV is supported')
        if channels < 1 or rate < 1 or frames < 1:
            raise ValueError('empty or invalid WAV source')
        payload_bytes = 0
        while block := stream.readframes(65536):
            payload_bytes += len(block)
        if payload_bytes != frames * channels * width:
            raise ValueError('WAV payload does not match declared frames')
    return {'channels': channels, 'sample_width': width, 'sample_rate': rate,
            'n_frames': frames, 'duration_seconds': frames / rate}


def _groups(source_records):
    """Connected components prevent known shared speakers crossing any split."""
    parents = {r['recording']: r['recording'] for r in source_records}

    def find(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    speaker_recording = {}
    for source in source_records:
        for speaker in source['speaker_keys']:
            if speaker in speaker_recording:
                parents[find(source['recording'])] = find(speaker_recording[speaker])
            else:
                speaker_recording[speaker] = source['recording']
    components = {}
    for recording in sorted(parents):
        components.setdefault(find(recording), []).append(recording)
    groups = {}
    for members in components.values():
        key = 'group_' + hashlib.sha256('\n'.join(members).encode()).hexdigest()[:16]
        groups.update({member: key for member in members})
    return groups


def prepare_sources(catalog, *, max_seconds):
    """Require an explicit recording/EAF/WAV catalog and return separate views.

    Speaker keys are compared only within this corpus. Multi-corpus callers
    must prepare independently; the function does not equate cross-corpus IDs.
    All explicit tx units are imported unless an exact source-annotation
    disposition excludes them. Any overlap excludes every involved unit.
    Duration exclusions are declared at admission and never truncated silently.
    """
    if not isinstance(max_seconds, (float, int)) or not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError('max_seconds must be finite and positive')
    if not isinstance(catalog, list) or not catalog:
        raise ValueError('a nonempty explicit source catalog is required')
    recordings, audio_paths, audio_hashes = set(), set(), set()
    sources, records = [], []
    speaker_complete = True
    for source in catalog:
        recording = source.get('recording')
        if not isinstance(recording, str) or not recording or recording in recordings:
            raise ValueError('missing or duplicate recording identity')
        recordings.add(recording)
        audio = Path(source['audio']).resolve(strict=True)
        annotation = Path(source['annotation']).resolve(strict=True)
        if audio in audio_paths:
            raise ValueError('duplicate audio path in source catalog')
        audio_paths.add(audio)
        audio_hash = file_digest(audio)
        if audio_hash in audio_hashes:
            raise ValueError('duplicate audio content across recording identities')
        audio_hashes.add(audio_hash)
        media_alias = source.get('annotation_media_filename', audio.name)
        if (not isinstance(media_alias, str) or not media_alias
                or Path(media_alias).name != media_alias
                or '/' in media_alias or '\\' in media_alias or '\x00' in media_alias
                or not media_alias.endswith('.wav')
                or (media_alias != audio.name and not audio.name.endswith('_' + media_alias))):
            raise ValueError('invalid annotation media filename alias')
        xml = annotation.read_text(encoding='utf-8')
        if '<!DOCTYPE' in xml or '<!ENTITY' in xml:
            raise ValueError('XML entity declarations are not supported')
        root = ET.fromstring(xml)
        media = root.findall('./HEADER/MEDIA_DESCRIPTOR')
        media_names = {Path(unquote(urlparse(m.get('MEDIA_URL', '')).path)).name
                       for m in media if m.get('MIME_TYPE') == 'audio/x-wav'}
        if len(media) != 1 or media_names != {media_alias}:
            raise ValueError('explicit annotation/audio media identity disagrees')
        info = wav_info(audio)
        declared_tiers = source.get('transcription_tiers')
        if declared_tiers is None:
            tiers = [t.get('TIER_ID') for t in root.findall('./TIER')
                     if t.get('TIER_ID', '') == 'tx' or t.get('TIER_ID', '').startswith('tx@')]
        else:
            if (not isinstance(declared_tiers, list) or not declared_tiers
                    or any(not isinstance(tier, str) or not tier for tier in declared_tiers)
                    or len(set(declared_tiers)) != len(declared_tiers)):
                raise ValueError('explicit transcription_tiers must be a nonempty unique list')
            tiers = declared_tiers
        units, annotation_exclusions = read_transcription(
            xml, recording, tiers, info['duration_seconds'],
            annotation_exclusions=source.get('annotation_exclusions', []), return_audit=True,
            allow_other_tiers=declared_tiers is not None)
        speaker_keys = {r['speaker_key'] for r in units + annotation_exclusions}
        speakers = sorted(k for k in speaker_keys if k)
        speaker_complete &= all(bool(k) for k in speaker_keys)
        source_record = {'recording': recording, 'annotation': str(annotation),
                         'annotation_sha256': file_digest(annotation),
                         'audio': str(audio), 'audio_sha256': audio_hash,
                         'speaker_keys': speakers, 'transcription_tiers': list(tiers),
                         'annotation_exclusions': annotation_exclusions, **info}
        sources.append(source_record)
        records.extend((unit, source_record) for unit in units)
    groups = _groups(sources)
    overlaps = set()
    for source in sources:
        units = sorted((u for u, s in records if s is source),
                       key=lambda r: (r['start_seconds'], r['end_seconds'], r['id']))
        active = []
        for unit in units:
            active = [other for other in active if other['end_seconds'] > unit['start_seconds']]
            for other in active:
                overlaps.update([unit['id'], other['id']])
            active.append(unit)
    inputs, references, exclusions = [], [], []
    for unit, source in records:
        duration = unit['end_seconds'] - unit['start_seconds']
        reason = 'overlap' if unit['id'] in overlaps else 'duration_above_limit' if duration > max_seconds else None
        group = groups[source['recording']]
        if reason:
            exclusions.append({'id': unit['id'], 'group': group, 'reason': reason,
                               'start_seconds': unit['start_seconds'],
                               'end_seconds': unit['end_seconds']})
            continue
        rate = source['sample_rate']
        input_record = {'id': unit['id'], 'group': group,
                        'recording': source['recording'], 'audio': source['audio'],
                        'audio_sha256': source['audio_sha256'], 'sample_rate': rate,
                        'channels': source['channels'], 'sample_width': source['sample_width'],
                        'start_frame': math.floor(unit['start_seconds'] * rate),
                        'end_frame': min(source['n_frames'], math.ceil(unit['end_seconds'] * rate))}
        if unit.get('boundary_rounding_clamp_ms', 0.0):
            input_record['boundary_rounding_clamp_ms'] = unit['boundary_rounding_clamp_ms']
        inputs.append(input_record)
        references.append({'id': unit['id'], 'group': group, 'text': unit['text']})
    return {'schema_version': 1, 'sources': sources, 'inputs': inputs,
            'references': references, 'exclusions': exclusions,
            'annotation_exclusions': [x for source in sources for x in source['annotation_exclusions']],
            'recording_groups': groups,
            'audit': {'n_recordings': len(sources), 'n_annotations': len(records),
                      'n_eligible': len(inputs), 'n_excluded': len(exclusions),
                      'n_source_annotation_exclusions': sum(len(s['annotation_exclusions']) for s in sources),
                      'n_boundary_rounding_clamps': sum(u['boundary_rounding_clamp_ms'] > 0 for u, _ in records),
                      'n_groups': len(set(groups.values())),
                      'speaker_identity_complete': speaker_complete,
                      'independent_unit': 'speaker_connected_recording_component' if speaker_complete else 'recording',
                      'unknown_speaker_scope': None if speaker_complete else 'Known shared speakers remain grouped; independence for unidentified voices is not verified.',
                      'max_seconds': max_seconds, 'overlap_policy': 'exclude_all_involved_units',
                      'source_audio_verified': True}}


def assign_splits(prepared, *, train_groups, dev_groups, seed):
    """Assign eligible source components before outputs; preserve empty sources."""
    if type(train_groups) is not int or type(dev_groups) is not int or min(train_groups, dev_groups) < 1:
        raise ValueError('train and dev need positive integer group counts')
    eligible = {r['group'] for r in prepared['inputs']}
    groups = sorted(set(prepared['recording_groups'].values()))
    # Components without an eligible unit are retained in the audit but cannot
    # supply examples to any scientific split. Refuse a partly-empty assignment.
    if eligible != set(groups):
        raise ValueError('each assigned group must have eligible audio units')
    if len(groups) <= train_groups + dev_groups:
        raise ValueError('split needs a nonempty held-out test group')
    if type(seed) is not int:
        raise ValueError('split seed must be an integer')
    random.Random(seed).shuffle(groups)
    assignment = {g: 'train' if i < train_groups else 'dev' if i < train_groups + dev_groups else 'test'
                  for i, g in enumerate(groups)}
    return {recording: assignment[group]
            for recording, group in prepared['recording_groups'].items()}
