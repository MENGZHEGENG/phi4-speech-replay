# Speech documentation evaluation

This repository contains reusable source preparation, transcription scoring,
and a fixed recorded-audio versus duration-matched zero-waveform replay for
Phi-4 Multimodal. Synthetic tests exercise the lightweight tools and a small
generated audio fixture. No source recordings, references, model weights, or
generated transcriptions are stored here. Obtain each source and model under
its own terms, and keep input files and replay outputs on storage approved for
that material. No software license is specified; reuse terms require author
approval.

## Lightweight checks

Python 3.11 or newer runs the source preparation and scoring commands. Install
the lightweight test dependencies and run the suite from this directory:

```sh
python3.11 -m pip install -r requirements-test.txt
python3.11 -m unittest discover -s tests -v
```

The API in `documentation_eval/core.py` scores exact character and word error
rates, joins predictions by example identity, records source-group totals and
decoding collapse signals, and compares paired revisions. Candidate selection
requires at least two distinct nonempty alternatives and accepts only JSON
with one integer `choice` field. Invalid responses use acoustic top-1 and
retain a separate fallback flag.

Text processing composes Unicode to NFC and collapses consecutive whitespace
to one space. Character error rate counts code points, including those spaces.
Case, diacritics, punctuation, and apostrophes remain significant. Word error
rate tokenizes on whitespace. Corpus rates divide total edits by total
reference units. Rates may exceed 100% due to insertions. Empty references,
duplicate identities, and unequal prediction coverage stop evaluation. Empty
hypotheses remain scoreable deletions and are reported separately.

Each reference requires `id`, `group`, and `text`; each prediction requires
`id` and `text`. Group identifiers represent the independent source unit
specified by the study and must not contain personal information. The split
helper requires every source group to appear in exactly one specified split.
It does not infer speakers or validate recording timestamps.

## Source preparation

The ELAN reader follows reference annotations to their timed parents. It
accepts at most 0.5 ms of endpoint overrun, consistent with millisecond ELAN
timestamps over sample-exact WAV durations, and records any crop adjustment.
Larger overruns fail unless the source catalog explicitly lists the annotation
ID, tier, exact start/end milliseconds, and a reason under that recording's
`annotation_exclusions`. The values must match the source EAF and the interval
must exceed the WAV. The resulting local audit retains these dispositions;
model inputs and references omit excluded annotations. Review such
dispositions from source evidence before running a model.

`documentation_eval/eaf.py` reads explicitly named DoReCo ELAN transcription
tiers with direct or reference-inherited timing. It checks annotation
identity, timestamp availability, and source-duration bounds, preserves source
text, and rejects missing, empty, cyclic, or broken-reference transcription
units. A tier's meaning and source terms require separate review. Speaker keys
from source annotations must stay private unless a permitted nonidentifying
mapping is established.

DoReCo tier selection defaults to `tx` and `tx@...`. For another archive,
place its exact aligned tier IDs in that source's `transcription_tiers` list in
the catalog. Use the archive's documentation to identify each selected tier's
role; a tier name alone does not establish whether it is a draft, a correction,
or a validated transcript. In the scoring commands, a selected tier is the
reference representation being compared, not a finding that its text is
correct.

`documentation_eval/corpus.py` accepts explicit pairs of ELAN annotations and
integer PCM WAV recordings. It checks the source media name, actual PCM
payload, audio duration, duplicate files, and timestamps. It preserves every
transcription in the local reference view. It excludes every unit involved in
a time overlap and units above an explicitly supplied duration limit, recording
each exclusion. It links recordings with any shared speaker into connected
groups, including speakers in excluded units. Missing speaker identities are
reported and never treated as proof of speaker independence. Grouping requires
one corpus at a time; speaker codes from distinct corpora must not be equated.

Create a JSON catalog listing `recording`, `annotation`, and `audio` for each
source. Relative paths resolve from the catalog's directory. After permissions
and source attribution have been verified separately, prepare split views with:

```sh
python3.11 -m documentation_eval prepare --catalog catalog.json --output prepared \
  --max-seconds 30 --train-groups 2 --dev-groups 1 --seed 17
```

These values illustrate command syntax and are not an approved study design.
The source must supply enough eligible connected groups for each split. The
command creates `inputs_train.jsonl`, `inputs_dev.jsonl`, `inputs_test.jsonl`,
separate reference files, a local source audit, and a split assignment. Model
inputs contain audio locations and frame intervals; they omit reference text,
translations, glosses, and speaker keys. Successful source preparation does not
verify model execution or data permission. Existing output directories are
never overwritten. Do not distribute generated source audits, references, or
recordings through this package.

For an archive-level replay that uses every eligible unit without making a
train/dev/test split, prepare one corpus at a time with:

```sh
python3.11 -m documentation_eval prepare-cohort --catalog catalog.json \
  --output prepared --max-seconds 30
```

The catalog uses the same source fields as above and may specify
`transcription_tiers` for an explicit non-DoReCo tier. This command writes
`model_inputs.jsonl`, `references.jsonl`, `local_source_audit.json`, and
`cohort_receipt.json`. The input and reference files contain local identifiers,
audio paths, or source text and must stay on storage approved for those data.
The receipt binds the catalog, source code, preparation settings, counts, and
output digests; it records preparation only and is not evidence that a model was run.

## Fixed speech replay

The replay uses `microsoft/Phi-4-multimodal-instruct` at revision
`93f923e1a7727d1c4f446756212d9d3e8fcc5d81`, float16 weights, eager attention,
greedy decoding, and a 128-token generation limit. For each input it sends the
same prompt once with the audio and once with a same-duration zero waveform.
The processor must return a nonempty audio tensor in both conditions. The
replay runs offline against a local model directory whose path contains the
pinned revision. Before loading it, the harness verifies 22 pinned model files
against `model-snapshot.lock.json`, including all eight Python source files at
that revision. It rejects unlisted Python modules and Python bytecode or cache
directories so the trusted code set stays fixed. Git blob SHA-1 checks ordinary
files; SHA-256 checks the weight shards and tokenizer. The run receipt records
input and output checksums, model-file digests, code digest, processor tensor
summary, decoding settings, and runtime versions.

The validated runtime used Python 3.11.16, PyTorch 2.6.0+cu124, Transformers
4.48.2, NumPy 2.4.6, SoundFile 0.14.0, Tokenizers 0.21.2, and CUDA build 12.4.
Install the CUDA-enabled PyTorch build using the official PyTorch 2.6.0 CUDA
12.4 command, then install the pinned replay dependencies:

```sh
python3.11 -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124
python3.11 -m pip install -r requirements-replay.txt
```

Retrieve the model snapshot at the revision above using the model provider's
documented access and terms. Save it in a local directory whose name contains
the revision, for example `phi4mm_93f923e1a7727d1c4f446756212d9d3e8fcc5d81`.
The run command accepts the `model_inputs.jsonl` file from `prepare-cohort`,
with one record per audio segment and fields `id`, `group`, `audio`,
`audio_sha256`, `sample_rate`, `start_frame`, and `end_frame`. Paths must point
to locally authorized recordings. Reference text is forbidden in model-input
records and stays in the separate `references.jsonl` file. For example, after
preparing one authorized source cohort:

```sh
python3.11 -m documentation_eval replay --inputs prepared/model_inputs.jsonl \
  --model-root /authorized/models/phi4mm_93f923e1a7727d1c4f446756212d9d3e8fcc5d81 \
  --language 'Arapaho' --output-dir replay_arapaho --max-new-tokens 128
```

The output directory contains `audio_predictions.jsonl`,
`silence_predictions.jsonl`, and `run_receipt.json`. Prediction files contain
source identities and generated text; keep them with the protected inputs.
Score the two conditions against a separate reference file with:

```sh
python3.11 -m documentation_eval score --references prepared/references.jsonl \
  --baseline replay_arapaho/silence_predictions.jsonl \
  --candidate replay_arapaho/audio_predictions.jsonl \
  --resamples 10000 --seed 23 --output scores.json
```

To test generation-ceiling sensitivity, add `--prefix-sensitivity` to `replay`.
The command makes one greedy generation up to 512 new tokens per input and
decodes its nested 128-, 256-, and 512-token prefixes. It does not make three
separate model calls. The option writes six prediction files, one for each
condition and ceiling, such as `audio_predictions_128.jsonl` and
`silence_predictions_512.jsonl`; all contain source identities and generated
text and must remain with the protected inputs. The run receipt records a
checksum for each file and the shared 512-token generation setting.

```sh
python3.11 -m documentation_eval replay --inputs prepared/model_inputs.jsonl \
  --model-root /authorized/models/phi4mm_93f923e1a7727d1c4f446756212d9d3e8fcc5d81 \
  --language 'Arapaho' --output-dir replay_arapaho_prefix \
  --prefix-sensitivity
```

Score each ceiling separately by using its matching prediction pair, for
example, the 128-token prefix:

```sh
python3.11 -m documentation_eval score --references prepared/references.jsonl \
  --baseline replay_arapaho_prefix/silence_predictions_128.jsonl \
  --candidate replay_arapaho_prefix/audio_predictions_128.jsonl \
  --resamples 10000 --seed 23 --output scores_128.json
```

Repeat with the 256- and 512-token files to compare all three prefixes.
The 128-token output is the parity check against the stored primary run; exact
text agreement must be verified before combining the results. Prefix outputs
and the separate baseline hypotheses are not distributed by this repository.

The scorer reports paired character and word error differences and percentile
intervals obtained by resampling whole declared source groups. With one group,
the interval is explicitly unsupported. Small group counts constrain
inference, and an interval containing zero does not establish equivalence. The
score report checks calculations and exact identity coverage; the separate run
receipt binds the model call. A zero-waveform condition is a diagnostic
counterfactual, not an ASR baseline. Reference agreement does not establish
transcript truth, linguistic adequacy, or documentation utility.

No recordings, transcripts, model weights, or third-party annotations are
distributed. Separately acquired data and models retain their original terms.
No software license is specified; reuse rights await author approval.
