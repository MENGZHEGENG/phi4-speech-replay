"""User-facing speech replay command tests."""

import os
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch


RELEASE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE_ROOT))

MODEL_FILE_HASHES = {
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


class FakeTensor:
    def __init__(self, shape, payload=0.0):
        self.shape = shape
        self.payload = payload

    def numel(self):
        return 1

    def to(self, _device):
        return self

    def __getitem__(self, _selection):
        return self


class FakeProcessor:
    def __call__(self, *, text, audios, return_tensors):
        audio, _sample_rate = audios[0]
        return {
            "input_ids": FakeTensor((1, 2)),
            "audio_values": FakeTensor((1, len(audio)), float(audio.sum())),
        }

    def batch_decode(self, tokens, **_kwargs):
        return [f"synthetic:{tokens.payload:.3f}"]


class FakeModel:
    def parameters(self):
        return iter([SimpleNamespace(device="cpu")])

    def generate(self, *, input_ids, audio_values, max_new_tokens, do_sample):
        if max_new_tokens != 128 or do_sample is not False:
            raise AssertionError("the replay changed the frozen decoding settings")
        return FakeTensor((1, 3), audio_values.payload)


class PrefixTensor:
    def __init__(self, values):
        self.values = list(values)
        self.shape = (1, len(self.values))

    def __getitem__(self, selection):
        if isinstance(selection, tuple):
            selection = selection[1]
            if isinstance(selection, int):
                return PrefixScalar(self.values[selection])
        return PrefixTensor(self.values[selection])

    def item(self):
        return self.values[0]


class PrefixScalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class PrefixProcessor:
    def __call__(self, *, text, audios, return_tensors):
        return {"input_ids": FakeTensor((1, 2)),
                "audio_values": FakeTensor((1, 4), float(sum(audios[0][0])))}

    def batch_decode(self, tokens, **_kwargs):
        return [f"n={len(tokens.values)};last={tokens.values[-1]}"]


class PrefixModel:
    generation_config = SimpleNamespace(eos_token_id=999)

    def __init__(self):
        self.calls = []

    def parameters(self):
        return iter([SimpleNamespace(device="cpu")])

    def generate(self, *, input_ids, audio_values, max_new_tokens, do_sample):
        self.calls.append((max_new_tokens, do_sample))
        return PrefixTensor([7, 8, *range(max_new_tokens)])


class SpeechReplayCliTests(unittest.TestCase):
    def make_synthetic_model_snapshot(self, root, lock_path):
        from documentation_eval import speech_replay

        root.mkdir(parents=True)
        files = {}
        expected = {}
        for name, algorithm in MODEL_FILE_HASHES.items():
            content = ("synthetic model file: " + name).encode("utf-8")
            path = root / name
            path.write_bytes(content)
            if algorithm == "sha256":
                digest = hashlib.sha256(content).hexdigest()
            else:
                git_blob = b"blob " + str(len(content)).encode("ascii") + b"\0" + content
                digest = hashlib.sha1(git_blob).hexdigest()
            files[name] = {
                "algorithm": algorithm,
                "digest": digest,
                "size_bytes": len(content),
            }
            expected[name] = digest
        lock = {
            "model_repo": speech_replay.MODEL_REPO,
            "model_revision": speech_replay.MODEL_REVISION,
            "files": files,
        }
        lock_path.write_text(json.dumps(lock, sort_keys=True), encoding="utf-8")
        return expected

    def test_committed_model_lock_covers_every_required_snapshot_file(self):
        from documentation_eval import speech_replay

        lock = json.loads(speech_replay.MODEL_LOCK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(lock["model_repo"], speech_replay.MODEL_REPO)
        self.assertEqual(lock["model_revision"], speech_replay.MODEL_REVISION)
        self.assertEqual(set(lock["files"]), set(speech_replay.MODEL_FILE_ALGORITHMS))
        for name, algorithm in speech_replay.MODEL_FILE_ALGORITHMS.items():
            entry = lock["files"][name]
            expected_digest_length = 64 if algorithm == "sha256" else 40
            self.assertEqual(entry["algorithm"], algorithm)
            self.assertEqual(len(entry["digest"]), expected_digest_length)
            self.assertTrue(all(char in "0123456789abcdef" for char in entry["digest"]))
            self.assertGreater(entry["size_bytes"], 0)

    def test_replay_requirements_pin_model_custom_code_dependencies(self):
        requirements = (RELEASE_ROOT / "requirements-replay.txt").read_text(
            encoding="utf-8"
        ).splitlines()
        self.assertTrue({"backoff==2.2.1", "peft==0.13.2", "scipy==1.17.1"}
                        .issubset(set(requirements)))

    def test_model_snapshot_verifies_pinned_file_bytes_not_just_directory_name(self):
        from documentation_eval import speech_replay

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / speech_replay.MODEL_REVISION
            lock_path = Path(temporary) / "model-snapshot.lock.json"
            expected = self.make_synthetic_model_snapshot(root, lock_path)
            verified = speech_replay.verify_model_snapshot(root, lock_path)
            self.assertEqual(verified["file_digests"], expected)
            self.assertEqual(verified["n_files"], len(MODEL_FILE_HASHES))

            shard = root / "model-00001-of-00003.safetensors"
            shard.write_bytes(b"x" * shard.stat().st_size)
            with self.assertRaisesRegex(ValueError, "checksum differs"):
                speech_replay.verify_model_snapshot(root, lock_path)

    def test_revision_named_empty_directory_fails_model_snapshot_check(self):
        from documentation_eval import speech_replay

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / speech_replay.MODEL_REVISION
            root.mkdir()
            lock_path = Path(temporary) / "model-snapshot.lock.json"
            expected = self.make_synthetic_model_snapshot(
                Path(temporary) / "fixture", lock_path
            )
            self.assertTrue(expected)
            with self.assertRaisesRegex(ValueError, "model file is missing"):
                speech_replay.verify_model_snapshot(root, lock_path)

    def test_model_snapshot_rejects_unlocked_python_modules(self):
        from documentation_eval import speech_replay

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / speech_replay.MODEL_REVISION
            lock_path = Path(temporary) / "model-snapshot.lock.json"
            self.make_synthetic_model_snapshot(root, lock_path)
            (root / "unexpected_helper.py").write_text("raise RuntimeError()\n")
            with self.assertRaisesRegex(ValueError, "unexpected model code"):
                speech_replay.verify_model_snapshot(root, lock_path)

    def test_replay_command_exposes_the_pinned_run_inputs(self):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(RELEASE_ROOT)
        result = subprocess.run(
            [sys.executable, "-m", "documentation_eval", "replay", "--help"],
            cwd=RELEASE_ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for option in ("--inputs", "--model-root", "--language", "--output-dir",
                       "--max-new-tokens", "--prefix-sensitivity"):
            self.assertIn(option, result.stdout)

    def test_synthetic_replay_pairs_conditions_and_binds_run_inputs(self):
        import numpy as np
        import soundfile as sf
        from documentation_eval import speech_replay
        self.assertTrue(callable(getattr(speech_replay, "run_replay", None)),
                        "replay must execute the paired inference")

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_root = root / "phi4mm_93f923e1a7727d1c4f446756212d9d3e8fcc5d81"
            model_lock = root / "model-snapshot.lock.json"
            model_file_digests = self.make_synthetic_model_snapshot(
                model_root, model_lock
            )
            audio_path = root / "synthetic.wav"
            sf.write(audio_path, np.array([0.25, -0.125, 0.5, 0.0], dtype=np.float32),
                     16000, subtype="PCM_16")
            audio_sha = hashlib.sha256(audio_path.read_bytes()).hexdigest()
            input_path = root / "inputs.jsonl"
            input_record = {
                "id": "synthetic-1",
                "group": "synthetic-group",
                "audio": str(audio_path),
                "audio_sha256": audio_sha,
                "sample_rate": 16000,
                "start_frame": 0,
                "end_frame": 4,
            }
            input_path.write_text(json.dumps(input_record) + "\n", encoding="utf-8")
            output_dir = root / "run"
            runtime = {"python": "3.11.16", "torch": "2.6.0+cu124",
                       "torch_cuda_build": "12.4", "cuda_available": True,
                       "transformers": "4.48.2",
                       "numpy": "2.4.6", "soundfile": "0.14.0",
                       "tokenizers": "0.21.2"}
            fake_torch = SimpleNamespace(inference_mode=nullcontext)
            with patch.dict(sys.modules, {"torch": fake_torch}), \
                    patch.object(speech_replay, "runtime_record", return_value=runtime):
                receipt = speech_replay.run_replay(
                    input_path, model_root,
                    "Arapaho", output_dir,
                    loader=lambda _path: (FakeModel(), FakeProcessor()),
                    model_lock_path=model_lock,
                )

            audio_rows = [json.loads(line) for line in
                          (output_dir / "audio_predictions.jsonl").read_text().splitlines()]
            silence_rows = [json.loads(line) for line in
                            (output_dir / "silence_predictions.jsonl").read_text().splitlines()]
            self.assertEqual([item["id"] for item in audio_rows], ["synthetic-1"])
            self.assertEqual([item["id"] for item in silence_rows], ["synthetic-1"])
            self.assertNotEqual(audio_rows[0]["text"], silence_rows[0]["text"])
            self.assertEqual(receipt["input_sha256"], hashlib.sha256(input_path.read_bytes()).hexdigest())
            self.assertEqual(receipt["runtime"], runtime)
            self.assertEqual(receipt["n_examples"], 1)
            self.assertEqual(receipt["model_file_digests"], model_file_digests)
            self.assertEqual(receipt["n_verified_model_files"], len(MODEL_FILE_HASHES))
            self.assertEqual(receipt["model_snapshot_lock_sha256"],
                             hashlib.sha256(model_lock.read_bytes()).hexdigest())
            self.assertEqual(receipt["model_revision"],
                             "93f923e1a7727d1c4f446756212d9d3e8fcc5d81")
            self.assertIn("processor_keys", receipt)
            self.assertIn("audio_values", receipt["processor_keys"])
            requirement_path = RELEASE_ROOT / "requirements-replay.txt"
            self.assertEqual(receipt["requirements_sha256"],
                             hashlib.sha256(requirement_path.read_bytes()).hexdigest())

            with self.assertRaisesRegex(ValueError, "prefix sensitivity requires a 512-token cap"):
                speech_replay.run_replay(
                    input_path, model_root, "Arapaho", root / "invalid-prefix-run",
                    max_new_tokens=256, prefix_sensitivity=True,
                    model_lock_path=model_lock,
                )

            prefix_model = PrefixModel()
            prefix_dir = root / "prefix-run"
            with patch.dict(sys.modules, {"torch": fake_torch}), \
                    patch.object(speech_replay, "runtime_record", return_value=runtime):
                prefix_receipt = speech_replay.run_replay(
                    input_path, model_root, "Arapaho", prefix_dir,
                    prefix_sensitivity=True,
                    loader=lambda _path: (prefix_model, PrefixProcessor()),
                    model_lock_path=model_lock,
                )

            self.assertEqual(prefix_model.calls, [(512, False), (512, False)])
            self.assertEqual(prefix_receipt["max_new_tokens"], 512)
            self.assertEqual(prefix_receipt["prefix_ceilings"], [128, 256, 512])
            for ceiling, last in ((128, 127), (256, 255), (512, 511)):
                for condition in ("audio", "silence"):
                    output_path = prefix_dir / f"{condition}_predictions_{ceiling}.jsonl"
                    output_rows = [json.loads(line) for line in
                                   output_path.read_text(encoding="utf-8").splitlines()]
                    self.assertEqual(output_rows[0]["text"],
                                     f"n={ceiling};last={last}")
                    self.assertEqual(
                        prefix_receipt["prefix_predictions"][str(ceiling)][condition]["sha256"],
                        hashlib.sha256(output_path.read_bytes()).hexdigest(),
                    )

    def test_ceiling_sensitivity_decodes_nested_prefixes_from_one_generation(self):
        from documentation_eval import speech_replay

        generate_prefixes = getattr(speech_replay, "generate_prefixes", None)
        self.assertTrue(callable(generate_prefixes),
                        "replay must expose nested generation-ceiling prefixes")
        model = PrefixModel()
        fake_torch = SimpleNamespace(inference_mode=nullcontext)
        with patch.dict(sys.modules, {"torch": fake_torch}):
            result = generate_prefixes(model, PrefixProcessor(),
                                       [0.25, -0.125, 0.5, 0.0], 16000,
                                       "prompt")

        self.assertEqual(model.calls, [(512, False)])
        self.assertEqual(result["texts"], {
            128: "n=128;last=127",
            256: "n=256;last=255",
            512: "n=512;last=511",
        })
        self.assertEqual(result["generated_tokens"], 512)

    def test_model_inputs_reject_reference_text(self):
        from documentation_eval import speech_replay
        load_inputs = getattr(speech_replay, "load_inputs", None)
        self.assertTrue(callable(load_inputs), "replay must validate its input file")

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "inputs.jsonl"
            record = {"id": "x", "group": "g", "audio": "audio.wav",
                      "audio_sha256": "0" * 64, "sample_rate": 16000,
                      "start_frame": 0, "end_frame": 1,
                      "reference_text": "private reference"}
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "reference text"):
                load_inputs(path)

    def test_model_inputs_reject_unrecognized_text_fields(self):
        from documentation_eval import speech_replay
        load_inputs = speech_replay.load_inputs

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "inputs.jsonl"
            record = {"id": "x", "group": "g", "audio": "audio.wav",
                      "audio_sha256": "0" * 64, "sample_rate": 16000,
                      "start_frame": 0, "end_frame": 1,
                      "translation": "private translation"}
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsupported input field"):
                load_inputs(path)

    def test_model_input_without_audio_tensor_is_rejected(self):
        from documentation_eval import speech_replay
        generate_one = getattr(speech_replay, "generate_one", None)
        self.assertTrue(callable(generate_one), "replay must validate processor inputs")

        class TextOnlyProcessor:
            def __call__(self, **_kwargs):
                return {"input_ids": FakeTensor((1, 2))}

        fake_torch = SimpleNamespace(inference_mode=nullcontext)
        with patch.dict(sys.modules, {"torch": fake_torch}):
            with self.assertRaisesRegex(ValueError, "no audio modality"):
                generate_one(FakeModel(), TextOnlyProcessor(), [0.0], 16000,
                             "prompt", 128)

    def test_audio_reader_rejects_a_segment_shorter_than_its_requested_interval(self):
        import numpy as np
        import soundfile as sf
        from documentation_eval import speech_replay

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "short.wav"
            sf.write(path, np.array([0.25, -0.125, 0.5, 0.0], dtype=np.float32),
                     16000, subtype="PCM_16")
            with self.assertRaisesRegex(ValueError, "shorter than requested"):
                speech_replay.load_audio_segment(path, 0, 5)


if __name__ == "__main__":
    unittest.main()
