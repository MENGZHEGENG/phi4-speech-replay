"""Source preparation, paired scoring, and an offline speech replay."""

import argparse
import hashlib
import json
from pathlib import Path

from .analysis import paired_bootstrap
from .corpus import assign_splits, file_digest, prepare_sources
from .speech_replay import run_replay_cli


def source_code_digest():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob('*.py')):
        digest.update(path.name.encode() + b'\0' + path.read_bytes() + b'\0')
    return digest.hexdigest()


def read_jsonl(path):
    with open(path, encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, data):
    with open(path, 'x', encoding='utf-8') as stream:
        stream.write(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_jsonl(path, rows):
    with open(path, 'x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def prepare(args):
    catalog_path = Path(args.catalog).resolve(strict=True)
    catalog = json.loads(catalog_path.read_text(encoding='utf-8'))
    if not isinstance(catalog, list):
        raise ValueError('catalog must be a list of explicit source pairs')
    for row in catalog:
        for key in ('audio', 'annotation'):
            row[key] = str((catalog_path.parent / row[key]).resolve(strict=True))
    prepared = prepare_sources(catalog, max_seconds=args.max_seconds)
    assignment = assign_splits(prepared, train_groups=args.train_groups,
                               dev_groups=args.dev_groups, seed=args.seed)
    by_id = {row['id']: row['recording'] for row in prepared['inputs']}
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    for split in ('train', 'dev', 'test'):
        inputs = [row for row in prepared['inputs'] if assignment[row['recording']] == split]
        refs = [row for row in prepared['references'] if assignment[by_id[row['id']]] == split]
        write_jsonl(output / ('inputs_' + split + '.jsonl'), inputs)
        write_jsonl(output / ('references_' + split + '.jsonl'), refs)
    # Full source/audit view is private and is never fed to a model adapter.
    write_json(output / 'private_source_audit.json', prepared)
    write_json(output / 'split_assignment.json', assignment)
    files = {p.name: file_digest(p) for p in sorted(output.iterdir())}
    write_json(output / 'receipt.json', {
        'schema_version': 1, 'purpose': 'source_preparation_only',
        'model_execution_verified': False, 'catalog_sha256': file_digest(catalog_path),
        'source_code_sha256': source_code_digest(), 'output_sha256': files,
        'parameters': {'max_seconds': args.max_seconds, 'train_groups': args.train_groups,
                       'dev_groups': args.dev_groups, 'split_seed': args.seed},
        'audit': prepared['audit']})


def prepare_cohort(args):
    catalog_path = Path(args.catalog).resolve(strict=True)
    catalog = json.loads(catalog_path.read_text(encoding='utf-8'))
    if not isinstance(catalog, list):
        raise ValueError('catalog must be a list of explicit source pairs')
    for source in catalog:
        for key in ('audio', 'annotation'):
            source[key] = str((catalog_path.parent / source[key]).resolve(strict=True))
    prepared = prepare_sources(catalog, max_seconds=args.max_seconds)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / 'model_inputs.jsonl', prepared['inputs'])
    write_jsonl(output / 'references.jsonl', prepared['references'])
    write_json(output / 'local_source_audit.json', prepared)
    files = {path.name: file_digest(path) for path in sorted(output.iterdir())}
    write_json(output / 'cohort_receipt.json', {
        'schema_version': 1,
        'purpose': 'cohort_preparation_only',
        'model_execution_verified': False,
        'catalog_sha256': file_digest(catalog_path),
        'source_code_sha256': source_code_digest(),
        'output_sha256': files,
        'parameters': {'max_seconds': args.max_seconds},
        'audit': prepared['audit'],
    })


def score(args):
    paths = {'references': args.references, 'baseline': args.baseline, 'candidate': args.candidate}
    inputs = {key: read_jsonl(path) for key, path in paths.items()}
    result = paired_bootstrap(inputs['references'], inputs['baseline'], inputs['candidate'],
                              resamples=args.resamples, seed=args.seed)
    write_json(args.output, {'schema_version': 1, 'model_execution_verified': False,
                             'purpose': 'paired_calculation_only',
                             'input_sha256': {key: file_digest(path) for key, path in paths.items()},
                             'source_code_sha256': source_code_digest(), 'analysis': result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare', help='audit explicit EAF/WAV pairs and freeze source splits')
    prep.add_argument('--catalog', required=True)
    prep.add_argument('--output', required=True)
    prep.add_argument('--max-seconds', required=True, type=float)
    prep.add_argument('--train-groups', required=True, type=int)
    prep.add_argument('--dev-groups', required=True, type=int)
    prep.add_argument('--seed', required=True, type=int)
    prep.set_defaults(function=prepare)
    cohort = commands.add_parser('prepare-cohort',
                                 help='prepare one full authorized source cohort without assigning splits')
    cohort.add_argument('--catalog', required=True)
    cohort.add_argument('--output', required=True)
    cohort.add_argument('--max-seconds', required=True, type=float)
    cohort.set_defaults(function=prepare_cohort)
    scorer = commands.add_parser('score', help='join paired predictions and estimate group uncertainty')
    for key in ('references', 'baseline', 'candidate', 'output'):
        scorer.add_argument('--' + key, required=True)
    scorer.add_argument('--resamples', required=True, type=int)
    scorer.add_argument('--seed', required=True, type=int)
    scorer.set_defaults(function=score)
    replay = commands.add_parser('replay', help='run the pinned speech model on authorized local audio')
    replay.add_argument('--inputs', required=True)
    replay.add_argument('--model-root', required=True)
    replay.add_argument('--language', required=True)
    replay.add_argument('--output-dir', required=True)
    replay.add_argument('--max-new-tokens', type=int, default=128)
    replay.add_argument('--prefix-sensitivity', action='store_true',
                        help='decode 128/256/512-token prefixes from one greedy 512-token run')
    replay.set_defaults(function=run_replay_cli)
    args = parser.parse_args()
    args.function(args)


if __name__ == '__main__':
    main()
