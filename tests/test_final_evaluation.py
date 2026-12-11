from argparse import Namespace
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from sacrebleu.metrics import BLEU, CHRF

from alignment_transfer_s2ut.data.manifest import manifest_hash
from alignment_transfer_s2ut.evaluation.metrics import evaluate
from alignment_transfer_s2ut.io import ArtifactStore, file_hash, read_json, read_jsonl, write_json, write_jsonl
from test_benchmark_colab import benchmark_runtime


@pytest.fixture
def final_tools(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import final_blaser
    import final_evaluation
    return final_evaluation, final_blaser


@pytest.fixture
def speech(tmp_path):
    rows, predictions = [], []
    units = ArtifactStore(tmp_path / "units")
    for index, text in enumerate(("A cat sat on a mat.", "These are four short words.", "How are you doing today?")):
        key = str(index)
        wave = tmp_path / (key + ".wav")
        sf.write(wave, np.cos(np.arange(3200) * (index + 1)) * .01, 16000)
        sha = file_hash(wave)
        rows.append(dict(pair_id=key, split="dev", ja_text="日本語 " + key, en_text=text,
                         ja_audio=str(wave), en_audio=str(wave), ja_sha256=sha, en_sha256=sha))
        predictions.append(dict(pair_id=key, checkpoint_hash="fixture", source_audio_hash=sha,
                                generated_audio_hash=sha, en_audio=str(wave), units=[0, 1, 3],
                                backend="fairseq", vocoder_hash="vocoder", inference_beta=0,
                                inference_config={"beam_size": 10}))
        units.put(key, {"split": "dev", "en_audio_hash": sha}, {"reduced_units": [0, 1, 2]})
    manifest, outputs, asr = [tmp_path / name for name in ("manifest.jsonl", "output.jsonl", "asr.yaml")]
    write_jsonl(manifest, rows)
    write_jsonl(outputs, predictions)
    asr.write_text("model: tested-asr\nrevision: " + "a" * 40 + "\n", encoding="utf-8")
    return rows, manifest, outputs, asr, units


def test_asr_resume_reuses_partial_hypotheses_and_scores_like_legacy(tmp_path, monkeypatch, speech, final_tools):
    tool, _ = final_tools
    rows, manifest, predictions, config, units = speech
    seen = []

    def transcribe(payload, generate_kwargs):
        index = len(seen)
        seen.append(payload)
        if index == 1:
            raise RuntimeError("temporary ASR failure")
        return {"text": rows[index if index < 2 else index - 1]["en_text"]}

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(pipeline=lambda *a, **k: transcribe))
    inputs = Namespace(output=tmp_path / "asr", manifest=manifest, predictions=predictions,
                       legacy_backup=None, asr_config=config, device="cpu")
    with pytest.raises(RuntimeError, match="Dev sample 1"):
        tool.score_asr(inputs)
    assert not (inputs.output / "dev-asr.json").exists()
    assert len(list((inputs.output / "hypotheses").glob("*.json"))) == 1
    result = tool.score_asr(inputs)
    assert len(seen) == 4
    assert tool.score_asr(inputs) == result
    assert len(seen) == 4

    expected = {row["pair_id"]: row["en_text"] for row in rows}
    assert result["asr_hypotheses"] == expected
    values = list(expected.values())
    remaining = iter(values)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        pipeline=lambda *a, **k: lambda *a, **k: {"text": next(remaining)}))
    legacy = evaluate(Namespace(output=tmp_path / "legacy.json", manifest=manifest, split="dev",
                       units=units.root, predictions=predictions, asr_config=config, device="cpu",
                       overwrite=False, resume=False))
    assert legacy["unit_error_rate"] == pytest.approx(1 / 3)
    assert legacy["asr_bleu"] == result["asr_bleu"]
    assert legacy["bleu_signature"] == result["bleu_signature"]
    recalculated = tool.asr_scores(list(expected), expected, result["asr_hypotheses"], chrf=True)
    assert recalculated["asr_chrf"]["score"] == CHRF().corpus_score(values, [values]).score
    assert "nw:0" in recalculated["asr_chrf"]["signature"]
    assert recalculated["asr_bleu"]["score"] == BLEU(tokenize="13a").corpus_score(values, [values]).score

    monkeypatch.setitem(sys.modules, "transformers", None)
    reused = evaluate(Namespace(output=tmp_path / "reused.json", manifest=manifest, split="dev",
                       units=None, predictions=predictions, asr_config=config, device="cpu",
                       overwrite=False, resume=False), previous_asr=tmp_path / "legacy.json")
    assert reused == result

    predictions_doc = read_jsonl(predictions)
    predictions_doc[0]["generated_audio_hash"] = "unexpected"
    write_jsonl(predictions, predictions_doc, overwrite=True)
    with pytest.raises(ValueError, match="resume contract changed"):
        tool.score_asr(inputs)


def test_legacy_asr_restores_verified_benchmark_zip(tmp_path, monkeypatch, speech, final_tools, benchmark_runtime):
    from alignment_transfer_s2ut.colab_runtime import identity_for
    tool, _ = final_tools
    rows, manifest, _, config, units = speech
    work, backup = tmp_path / "old", tmp_path / "drive"
    write_jsonl(work / "dev-predictions.jsonl", read_jsonl(tmp_path / "output.jsonl"))
    predictions = work / "dev-predictions.jsonl"
    remaining = iter(row["en_text"] for row in rows)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        pipeline=lambda *a, **k: lambda *a, **k: {"text": next(remaining)}))
    metrics = work / "dev-metrics.json"
    legacy = evaluate(Namespace(output=metrics, manifest=manifest, split="dev",
                       units=units.root, predictions=predictions, asr_config=config, device="cpu",
                       overwrite=False, resume=False))
    command = ["evaluate", "--manifest", str(manifest), "--predictions", str(predictions),
               "--output", str(metrics), "--asr-config", str(config)]
    packed = tmp_path / "packed"
    write_json(packed / "dev-metrics.json", legacy)
    benchmark_runtime.publish_packed(packed, backup, identity_for(command, work), 1)
    metrics.unlink()
    monkeypatch.setitem(sys.modules, "transformers", None)
    result = tool.score_asr(Namespace(output=tmp_path / "new", manifest=manifest, predictions=predictions,
                                    legacy_backup=backup, asr_config=config, device="cpu"))
    assert result["asr_hypotheses"] == legacy["asr_hypotheses"]
    assert result["asr_bleu"] == legacy["asr_bleu"]
    assert not metrics.exists()


def test_paired_bootstrap_deterministic_and_degenerate(final_tools):
    tool, _ = final_tools
    rows = [{"pair_id": str(i), "reference": text, "hypotheses": {
        "baseline": text, "identical": text, "different": "Alone on the long road."}}
        for i, text in enumerate(("How are you doing today?", "These are four short words.", "It is raining again."))]
    one = tool.paired_bootstrap(rows, samples=160)
    assert tool.paired_bootstrap(rows, samples=160) == one
    assert one[0]["delta_asr_bleu"] == 0
    assert one[0]["ci95"] == [0, 0] and one[0]["p_value"] == 1
    assert one[1]["delta_asr_bleu"] < 0 and one[1]["ci95"][1] < 0
    with pytest.raises(ValueError, match="unique"):
        tool.paired_bootstrap(rows + [rows[0]], samples=160)
    del rows[1]["hypotheses"]["different"]
    with pytest.raises(ValueError, match="same methods"):
        tool.paired_bootstrap(rows, samples=160)


def test_augmented_comparison_uses_ids_and_respects_disabled_metrics(tmp_path, speech, final_tools):
    tool, _ = final_tools
    rows, manifest, predictions, config, _ = speech
    record = tmp_path / "baseline.json"
    write_json(record, {"checkpoint_hash": "fixture", "checkpoint_updates": 123,
                        "training_budget": 400000, "method": "baseline"})
    refs = {row["pair_id"]: row["en_text"] for row in rows}
    asr = tmp_path / "asr.json"
    originals = dict(reversed(list(refs.items())))
    value = tool.asr_scores(list(refs), refs, originals, chrf=False)["asr_bleu"]
    write_json(asr, dict(checkpoint_hash="fixture", asr_hypotheses=originals,
             asr_bleu=value["score"], bleu_signature=value["signature"],
             evaluation_contract=dict(manifest_hash=manifest_hash(rows), predictions_hash=file_hash(predictions),
                                      asr_config_hash=file_hash(config))))
    args = Namespace(manifest=manifest, run=[("baseline", record, predictions, asr, "-", "-", "-")],
                     asr_bleu=False, chrf=True, bootstrap=False, revision="fixture", output=tmp_path / "compare",
                     asr_config=config)
    assert tool.compare(args)["samples"] == 3
    scores = read_json(args.output / "comparison.json")["models"][0]["metrics"]
    assert scores["asr_chrf"]["score"] == pytest.approx(100.)
    assert all(scores[k] is None for k in tool.METRICS if k != "asr_chrf")
    paired = read_jsonl(args.output / "dev-asr-pairs.jsonl")
    assert [row["hypotheses"]["baseline"] for row in paired] == list(refs.values())
    invalid = read_json(asr)
    invalid["asr_hypotheses"].pop("1")
    write_json(asr, invalid, overwrite=True)
    with pytest.raises(ValueError, match="complete Dev IDs"):
        tool.compare(args)


def test_reference_blaser_pairs_speech_and_resumes_scores(tmp_path, speech, final_tools, monkeypatch):
    import torch
    _, blaser = final_tools
    rows, manifest, predictions, _, _ = speech
    record = tmp_path / "record.json"
    write_json(record, {"checkpoint_hash": "fixture"})
    policy = {"sample_rate": 16000}
    calls = []
    monkeypatch.setattr(blaser, "runtime_policy", lambda device: policy.copy())
    monkeypatch.setattr(blaser, "model_card", lambda key: (key, {"model": key}))
    monkeypatch.setattr(blaser, "speech_encoder", lambda card, device: card)
    monkeypatch.setattr(blaser, "encode", lambda encoder, inputs: torch.full((len(inputs), 1024), 1.0 if encoder == "ja" else 2.0))

    class RefModel:
        def eval(self):
            return self

        def __call__(self, *, src, ref, mt):
            calls.append(len(mt))
            assert torch.all(src == 1) and torch.all(ref == 2) and torch.all(mt == 2)
            return (src + ref + mt).mean(dim=1, keepdim=True)

    monkeypatch.setitem(sys.modules, "sonar.models.blaser", SimpleNamespace(
        get_blaser_model_hub=lambda: SimpleNamespace(load=lambda *a, **k: RefModel())))
    device = torch.device("cpu")
    shared = tmp_path / "shared"
    blaser.references(rows, shared, device)
    args = Namespace(predictions=predictions, references=shared / "references.json", record=record)
    for _ in range(2):
        assert blaser.score(rows, args, tmp_path / "scores", device) == {"samples": 3, "score": 5.}
    assert calls == [3]
