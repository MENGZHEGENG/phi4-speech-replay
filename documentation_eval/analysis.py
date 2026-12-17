"""Paired percentile bootstrap over declared independent source groups."""

import math
import random
from .core import compare_predictions


def _quantile(values, probability):
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def paired_bootstrap(references, baseline, candidate, *, resamples, seed):
    if type(resamples) is not int or resamples < 1 or type(seed) is not int:
        raise ValueError('positive resample count and explicit integer seed required')
    paired = compare_predictions(references, baseline, candidate)
    old, new = paired['baseline'], paired['candidate']
    keys = sorted(old['per_group_totals'])
    harmed = dict.fromkeys(keys, 0)
    for unit in paired['paired_examples']:
        harmed[unit['group']] += unit['outcome'] == 'harmed'
    metrics = ['cer_difference_percent', 'wer_difference_percent', 'harmful_revision_percent']
    report = {'method': 'paired_percentile_group_bootstrap', 'seed': seed,
              'resamples': resamples, 'n_groups': len(keys),
              'n_examples': old['n_examples'],
              'point_estimates': {key: paired[key] for key in metrics},
              'comparison': paired,
              'intervals_95': None,
              'uncertainty_status': 'unsupported_single_group' if len(keys) == 1 else 'exploratory_group_interval',
              'interpretation': 'Resample independent groups, preserving all paired units and micro denominators. Small group counts constrain inference; zero-inclusive intervals do not establish equivalence.'}
    if len(keys) == 1:
        return report
    rng = random.Random(seed)
    samples = {key: [] for key in metrics}
    for _ in range(resamples):
        selected = rng.choices(keys, k=len(keys))
        reference_characters = reference_words = char_difference = word_difference = units = harmful = 0
        for key in selected:
            a, b = old['per_group_totals'][key], new['per_group_totals'][key]
            reference_characters += a['reference_characters']
            reference_words += a['reference_words']
            char_difference += b['character_edits'] - a['character_edits']
            word_difference += b['word_edits'] - a['word_edits']
            units += a['n_examples']
            harmful += harmed[key]
        samples['cer_difference_percent'].append(100.0 * char_difference / reference_characters)
        samples['wer_difference_percent'].append(100.0 * word_difference / reference_words)
        samples['harmful_revision_percent'].append(100.0 * harmful / units)
    report['intervals_95'] = {key: [_quantile(values, 0.025), _quantile(values, 0.975)]
                              for key, values in samples.items()}
    return report
