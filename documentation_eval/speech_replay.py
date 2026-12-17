"""Offline replay of the fixed audio-versus-silence speech-model comparison."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
from contextlib import ExitStack


MODEL_REPO = "microsoft/Phi-4-multimodal-instruct"
MODEL_REVISION = "93f923e1a7727d1c4f446756212d9d3e8fcc5d81"
PREFIX_CEILINGS = (128, 256, 512)
MODEL_LOCK_PATH = Path(__file__).resolve().parents[1] / "model-snapshot.lock.json"
MODEL_FILE_ALGORITHMS = {
    "added_tokens.json": "git_sha1",
    "config.json": "git_sha1",
    "configuration_phi4mm.py": "git_sha1",
    "generation_config.json": "git_sha1",
    "merges.txt": "git_sha1",
    "model-00001-of-00003.safetensors": "sha256",
    "model-00002-of-00003.safetensors": "sha256",
    "model-00003-of-00003.safetensors": "sha256",
    "model.safetensors.index.json": "git_sha1",
    "modeling_phi4mm.py": "git_sha1",
    "preprocessor_config.json": "git_sha1",
    "processing_phi4mm.py": "git_sha1",
    "processor_config.json": "git_sha1",
    "sample_finetune_speech.py": "git_sha1",
    "sample_finetune_vision.py": "git_sha1",
    "sample_inference_phi4mm.py": "git_sha1",
    "special_tokens_map.json": "git_sha1",
    "speech_conformer_encoder.py": "git_sha1",
    "tokenizer.json": "sha256",
    "tokenizer_config.json": "git_sha1",
    "vision_siglip_navit.py": "git_sha1",
    "vocab.json": "git_sha1",
}
MODEL_PYTHON_FILES = frozenset(
    name for name in MODEL_FILE_ALGORITHMS if name.endswith(".py")
)
REQUIRED_INPUT_FIELDS = {
    "id", "group", "audio", "audio_sha256", "sample_rate",
    "start_frame", "end_frame",
}
OPTIONAL_INPUT_FIELDS = {
    "recording", "channels", "sample_width", "boundary_rounding_clamp_ms",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_blob_sha1(path: Path) -> str:
    path = Path(path)
    size = path.stat().st_size
    digest = hashlib.sha1()
    digest.update(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_model_snapshot(model_root: Path,
                          lock_path: Path = MODEL_LOCK_PATH) -> dict:
    root = Path(model_root).resolve(strict=True)
    if MODEL_REVISION not in str(root):
        raise ValueError("model path must identify the pinned model revision")
    lock_path = Path(lock_path).resolve(strict=True)
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if (lock.get("model_repo") != MODEL_REPO
            or lock.get("model_revision") != MODEL_REVISION):
        raise ValueError("model lock does not identify the pinned repository revision")
    files = lock.get("files")
    if not isinstance(files, dict) or set(files) != set(MODEL_FILE_ALGORITHMS):
        raise ValueError("model lock has an incomplete or unexpected file set")

    observed_python_files = set()
    for path in root.rglob("*"):
        relative = path.relative_to(root).as_posix()
        if path.is_dir() and (path.name == "__pycache__" or path.is_symlink()):
            raise ValueError(f"unexpected model code directory: {relative}")
        if path.suffix in {".pyc", ".pyo"}:
            raise ValueError(f"unexpected model code bytecode: {relative}")
        if path.suffix == ".py":
            if relative not in MODEL_PYTHON_FILES:
                raise ValueError(f"unexpected model code file: {relative}")
            observed_python_files.add(relative)
    missing_python_files = MODEL_PYTHON_FILES - observed_python_files
    if missing_python_files:
        raise ValueError(
            "model file is missing: " + sorted(missing_python_files)[0]
        )

    verified = {}
    for name, algorithm in MODEL_FILE_ALGORITHMS.items():
        entry = files[name]
        if (not isinstance(entry, dict)
                or set(entry) != {"algorithm", "digest", "size_bytes"}
                or entry["algorithm"] != algorithm
                or type(entry["size_bytes"]) is not int
                or entry["size_bytes"] < 0):
            raise ValueError(f"model lock has an invalid entry for {name}")
        file_path = root / name
        try:
            resolved_file = file_path.resolve(strict=True)
        except FileNotFoundError as exc:
            raise ValueError(f"model file is missing: {name}") from exc
        if not resolved_file.is_file():
            raise ValueError(f"model file is not a regular file: {name}")
        if resolved_file.stat().st_size != entry["size_bytes"]:
            raise ValueError(f"model file size differs from lock: {name}")
        actual = (sha256_file(resolved_file) if algorithm == "sha256"
                  else git_blob_sha1(resolved_file))
        if actual != entry["digest"]:
            raise ValueError(f"model file checksum differs from lock: {name}")
        verified[name] = actual
    return {
        "lock_sha256": sha256_file(lock_path),
        "file_digests": verified,
        "n_files": len(verified),
    }


def source_code_digest() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode("utf-8") + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def build_prompt(language: str) -> str:
    if not isinstance(language, str) or not language.strip():
        raise ValueError("language must be a nonempty string")
    return (
        "<|user|><|audio_1|>Transcribe the spoken content in "
        f"{language} audio. Preserve the spoken form. Output only the "
        "transcript.<|end|><|assistant|>"
    )


def load_inputs(path: Path) -> tuple[list[dict], str]:
    records = []
    identities = set()
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"input line {line_number} is not an object")
            if REQUIRED_INPUT_FIELDS - set(record):
                raise ValueError(f"input line {line_number} lacks required fields")
            if {"text", "reference", "reference_text"} & set(record):
                raise ValueError("reference text must be kept outside model inputs")
            if set(record) - REQUIRED_INPUT_FIELDS - OPTIONAL_INPUT_FIELDS:
                raise ValueError(f"input line {line_number} has an unsupported input field")
            identity, group = record["id"], record["group"]
            if (not isinstance(identity, str) or not identity or identity in identities
                    or not isinstance(group, str) or not group):
                raise ValueError(f"input line {line_number} has an invalid identity")
            if any(type(record[field]) is not int
                   for field in ("sample_rate", "start_frame", "end_frame")):
                raise ValueError(f"input line {line_number} has an invalid audio interval")
            if (record["sample_rate"] < 1 or record["start_frame"] < 0
                    or record["end_frame"] <= record["start_frame"]):
                raise ValueError(f"input line {line_number} has an invalid audio interval")
            audio_hash = record["audio_sha256"]
            if (not isinstance(record["audio"], str) or not record["audio"]
                    or not isinstance(audio_hash, str) or len(audio_hash) != 64
                    or any(char not in "0123456789abcdef" for char in audio_hash)):
                raise ValueError(f"input line {line_number} has invalid audio provenance")
            identities.add(identity)
            records.append(record)
    if not records:
        raise ValueError("input cohort is empty")
    return records, sha256_file(path)


def load_audio_segment(path: Path, start_frame: int, end_frame: int):
    import numpy as np
    import soundfile as sf

    audio, sample_rate = sf.read(
        str(path), start=start_frame, stop=end_frame, always_2d=False
    )
    audio = np.asarray(audio)
    if audio.size == 0:
        raise ValueError("audio segment is empty")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if audio.ndim != 1:
        raise ValueError("audio must decode to a mono waveform")
    if audio.shape[0] != end_frame - start_frame:
        raise ValueError("audio segment is shorter than requested interval")
    return audio, sample_rate


def require_audio_modality(processed_inputs) -> None:
    try:
        keys = list(processed_inputs.keys())
    except AttributeError as exc:
        raise ValueError("processor output is not mapping-like") from exc
    audio_keys = [key for key in keys if "audio" in str(key).lower()]
    if not audio_keys:
        raise ValueError("processor output has no audio modality key")
    for key in audio_keys:
        value = processed_inputs[key]
        try:
            if value.numel() > 0:
                return
        except AttributeError:
            if value is not None:
                return
    raise ValueError("processor audio modality is empty")


def generate_one(model, processor, audio, sample_rate: int, prompt: str,
                 max_new_tokens: int) -> dict:
    import torch

    inputs = processor(text=prompt, audios=[(audio, sample_rate)], return_tensors="pt")
    require_audio_modality(inputs)
    device = next(model.parameters()).device
    inputs = {key: value.to(device) if hasattr(value, "to") else value
              for key, value in inputs.items()}
    with torch.inference_mode():
        generated = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False
        )
    prompt_length = inputs["input_ids"].shape[1]
    generated = generated[:, prompt_length:]
    text = processor.batch_decode(
        generated, skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    return {
        "text": text,
        "processor_keys": sorted(str(key) for key in inputs),
        "processor_shapes": {
            str(key): list(value.shape)
            for key, value in inputs.items() if hasattr(value, "shape")
        },
    }


def generate_prefixes(model, processor, audio, sample_rate: int,
                      prompt: str) -> dict:
    """Decode 128, 256, and 512-token prefixes from one greedy 512-token run."""
    import torch

    inputs = processor(text=prompt, audios=[(audio, sample_rate)], return_tensors="pt")
    require_audio_modality(inputs)
    device = next(model.parameters()).device
    inputs = {key: value.to(device) if hasattr(value, "to") else value
              for key, value in inputs.items()}
    with torch.inference_mode():
        generated = model.generate(
            **inputs, max_new_tokens=max(PREFIX_CEILINGS), do_sample=False
        )
    prompt_length = inputs["input_ids"].shape[1]
    new_ids = generated[:, prompt_length:]
    token_count = int(new_ids.shape[1])
    eos_value = getattr(getattr(model, "generation_config", None),
                        "eos_token_id", None)
    if eos_value is None:
        eos_ids = set()
    elif type(eos_value) is int:
        eos_ids = {eos_value}
    else:
        eos_ids = {int(value) for value in eos_value}
    last_token_id = int(new_ids[0, -1].item()) if token_count else None
    ended_with_eos = (last_token_id in eos_ids) if eos_ids else None
    texts = {}
    for ceiling in PREFIX_CEILINGS:
        prefix = new_ids[:, :min(token_count, ceiling)]
        texts[ceiling] = processor.batch_decode(
            prefix, skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
    return {
        "texts": texts,
        "generated_tokens": token_count,
        "ended_with_eos": ended_with_eos,
        "eos_token_ids": sorted(eos_ids),
        "last_token_id": last_token_id,
        "processor_keys": sorted(str(key) for key in inputs),
        "processor_shapes": {
            str(key): list(value.shape)
            for key, value in inputs.items() if hasattr(value, "shape")
        },
    }


def load_model(model_root: Path):
    root = Path(model_root).resolve(strict=True)
    verify_model_snapshot(root)
    return _load_verified_model(root)


def _load_verified_model(root: Path):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("the fixed replay requires a working CUDA device")
    processor = AutoProcessor.from_pretrained(
        str(root), trust_remote_code=True, local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(root),
        device_map=None,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        _attn_implementation="eager",
        low_cpu_mem_usage=False,
        local_files_only=True,
    )
    model = model.to("cuda")
    model.eval()
    return model, processor


def runtime_record() -> dict:
    import numpy
    import soundfile
    import torch
    import transformers

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "transformers": transformers.__version__,
        "numpy": numpy.__version__,
        "soundfile": soundfile.__version__,
        "tokenizers": importlib.metadata.version("tokenizers"),
    }


def run_replay(inputs_path: Path, model_root: Path, language: str,
               output_dir: Path, *, max_new_tokens: int = 128,
               prefix_sensitivity: bool = False,
               loader=None, model_lock_path: Path = MODEL_LOCK_PATH) -> dict:
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    if type(prefix_sensitivity) is not bool:
        raise ValueError("prefix_sensitivity must be a boolean")
    if prefix_sensitivity:
        if max_new_tokens not in (128, max(PREFIX_CEILINGS)):
            raise ValueError("prefix sensitivity requires a 512-token cap")
        max_new_tokens = max(PREFIX_CEILINGS)
    prompt = build_prompt(language)
    records, inputs_sha256 = load_inputs(inputs_path)
    model_verification = verify_model_snapshot(model_root, model_lock_path)
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir()
    try:
        if loader is None:
            model, processor = _load_verified_model(
                Path(model_root).resolve(strict=True)
            )
        else:
            model, processor = loader(model_root)
        prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        audio_hashes = {}
        processor_keys = set()
        processor_shapes = {}
        conditions = ("audio", "silence")
        if prefix_sensitivity:
            output_paths = {
                ceiling: {
                    condition: output_dir / f"{condition}_predictions_{ceiling}.jsonl"
                    for condition in conditions
                }
                for ceiling in PREFIX_CEILINGS
            }
        else:
            output_paths = {
                None: {
                    "audio": output_dir / "audio_predictions.jsonl",
                    "silence": output_dir / "silence_predictions.jsonl",
                }
            }
        with ExitStack() as stack:
            output_streams = {
                ceiling: {
                    condition: stack.enter_context(path.open("x", encoding="utf-8"))
                    for condition, path in condition_paths.items()
                }
                for ceiling, condition_paths in output_paths.items()
            }
            for record in records:
                audio_path = Path(record["audio"]).resolve(strict=True)
                key = str(audio_path)
                if key not in audio_hashes:
                    audio_hashes[key] = sha256_file(audio_path)
                if audio_hashes[key] != record["audio_sha256"]:
                    raise ValueError("audio bytes differ from the input record")
                audio, sample_rate = load_audio_segment(
                    audio_path, record["start_frame"], record["end_frame"]
                )
                if sample_rate != record["sample_rate"]:
                    raise ValueError("decoded sample rate differs from the input record")
                silence = audio * 0
                for condition, waveform in (("audio", audio), ("silence", silence)):
                    if prefix_sensitivity:
                        result = generate_prefixes(
                            model, processor, waveform, sample_rate, prompt
                        )
                        texts = result["texts"]
                    else:
                        result = generate_one(
                            model, processor, waveform, sample_rate, prompt,
                            max_new_tokens,
                        )
                        texts = {None: result["text"]}
                    processor_keys.update(result["processor_keys"])
                    for key, shape in result["processor_shapes"].items():
                        if key not in processor_shapes:
                            processor_shapes[key] = {
                                "min": list(shape), "max": list(shape)
                            }
                        else:
                            bounds = processor_shapes[key]
                            if len(shape) != len(bounds["min"]):
                                raise ValueError("processor tensor rank changed during replay")
                            bounds["min"] = [min(a, b) for a, b in zip(bounds["min"], shape)]
                            bounds["max"] = [max(a, b) for a, b in zip(bounds["max"], shape)]
                    for ceiling, text in texts.items():
                        stream = output_streams[ceiling][condition]
                        stream.write(json.dumps({
                            "id": record["id"],
                            "group": record["group"],
                            "text": text,
                        }, ensure_ascii=False, sort_keys=True) + "\n")
            for ceiling_streams in output_streams.values():
                for stream in ceiling_streams.values():
                    stream.flush()
                    os.fsync(stream.fileno())

        receipt = {
            "schema_version": 1,
            "state": "complete",
            "n_examples": len(records),
            "n_predictions_per_condition": len(records),
            "input_sha256": inputs_sha256,
            "model_snapshot_lock_sha256": model_verification["lock_sha256"],
            "model_file_digests": model_verification["file_digests"],
            "n_verified_model_files": model_verification["n_files"],
            "requirements_sha256": sha256_file(
                Path(__file__).resolve().parents[1] / "requirements-replay.txt"
            ),
            "source_code_sha256": source_code_digest(),
            "model_repo": MODEL_REPO,
            "model_revision": MODEL_REVISION,
            "language": language,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "dtype": "float16",
            "attention_implementation": "eager",
            "processor_keys": sorted(processor_keys),
            "processor_shape_ranges": processor_shapes,
            "runtime": runtime_record(),
        }
        if prefix_sensitivity:
            receipt["prefix_ceilings"] = list(PREFIX_CEILINGS)
            receipt["prefix_predictions"] = {
                str(ceiling): {
                    condition: {
                        "file": output_paths[ceiling][condition].name,
                        "sha256": sha256_file(output_paths[ceiling][condition]),
                    }
                    for condition in conditions
                }
                for ceiling in PREFIX_CEILINGS
            }
        else:
            receipt["audio_predictions_sha256"] = sha256_file(
                output_paths[None]["audio"]
            )
            receipt["silence_predictions_sha256"] = sha256_file(
                output_paths[None]["silence"]
            )
        receipt_path = output_dir / "run_receipt.json"
        with receipt_path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(receipt, ensure_ascii=False, sort_keys=True,
                                    indent=2, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        return receipt
    except Exception:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise


def run_replay_cli(args) -> None:
    receipt = run_replay(
        Path(args.inputs), Path(args.model_root), args.language,
        Path(args.output_dir), max_new_tokens=args.max_new_tokens,
        prefix_sensitivity=args.prefix_sensitivity,
    )
    print(json.dumps(receipt, sort_keys=True), flush=True)
