from argparse import Namespace
import importlib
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
    with pytest.raises(ValueError, match="complete evaluation IDs"):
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


@pytest.fixture
def extended_release(tmp_path, monkeypatch, final_tools, benchmark_runtime):
    from alignment_transfer_s2ut.benchmark_data import import_corpus
    monkeypatch.delenv("CORPUS_ROOT", raising=False)
    monkeypatch.delenv("S2ST_INPUT_MAP", raising=False)
    root = tmp_path / "new"
    release = root / "manifests/releases"
    old = tmp_path / "old"
    rows = []
    for i, split in enumerate(("train", "dev", "test", "test")):
        row = dict(pair_id=f"p{i}", split=split, qc_status="accepted",
                   ja_text=f"原文{i}", en_text=f"This is English sentence {i}.")
        for lang in ("ja", "en"):
            rel = Path("audio/16k") / lang / f"p{i}.wav"
            wav = (root if split == "test" else old) / rel
            wav.parent.mkdir(parents=True, exist_ok=True)
            sf.write(wav, .1 * np.sin(np.arange(3200) * (i + 1)), 16000)
            row.update({lang + "_wav_16k": "/other-vm/" + rel.as_posix(),
                        lang + "_sha256": file_hash(wav), lang + "_duration": .2})
        rows.append(row)
    write_jsonl(old / "accepted.jsonl", rows[:2])
    common = tmp_path / "common"
    import_corpus(old / "accepted.jsonl", old, common)
    write_jsonl(release / "accepted.jsonl", rows)
    write_json(release / "summary.json", dict(complete=True, accepted_pairs=4, train=dict(accepted=1),
               dev=dict(accepted=1), test=dict(accepted=2, total=3)))
    return root, release, common / "dataset-lock.json"


@pytest.mark.parametrize("error", ["absent", "incomplete", "count", "drift", "duplicate", "leak", "wav"])
def test_invalid_independent_release_rejected(tmp_path, extended_release, error):
    from prepare_test import stage_test
    root, release, lock = extended_release
    summary = read_json(release / "summary.json")
    rows = read_jsonl(release / "accepted.jsonl")
    if error == "absent":
        summary["test"]["accepted"] = 0
        rows = rows[:2]
    elif error == "incomplete":
        summary["complete"] = False
    elif error == "count":
        summary["test"]["accepted"] += 1
    elif error == "drift":
        rows[1]["en_text"] += " changed"
    elif error == "duplicate":
        rows[-1]["pair_id"] = "p1"
    elif error == "leak":
        rows[-1].update(ja_text=rows[0]["ja_text"], en_text=rows[0]["en_text"])
    else:
        rows[-1]["en_sha256"] = "0" * 64
    write_jsonl(release / "accepted.jsonl", rows, overwrite=True)
    write_json(release / "summary.json", summary, overwrite=True)
    with pytest.raises(ValueError, match="Test|accepted|Train/Dev|duplicate|audio checksum"):
        stage_test(root, release, lock, tmp_path / "vm", tmp_path / "packs")


def test_migrated_release_provenance(tmp_path, extended_release):
    from alignment_transfer_s2ut.data.manifest import text_manifest_hash
    from prepare_test import stage_test, verified_release
    root, release, lock = extended_release
    (root / "test-only").mkdir()
    (root / "audio").rename(root / "test-only/audio")
    summary = read_json(release / "summary.json")
    records = read_jsonl(release / "accepted.jsonl")
    hashes = {"accepted.jsonl": file_hash(release / "accepted.jsonl")}
    identities = {}
    for split in ("train", "dev", "test"):
        rows = [r for r in records if r["split"] == split]
        path = release / (split + ".jsonl")
        write_jsonl(path, rows)
        hashes[path.name] = file_hash(path)
        declared = [dict(r, ja_audio=r["ja_wav_16k"], en_audio=r["en_wav_16k"]) for r in rows]
        identities[split] = dict(speech_manifest_hash=manifest_hash(declared),
                                 text_manifest_hash=text_manifest_hash(declared))
    summary["release_sha256"] = hashes
    summary["migration"] = dict(train_dev_byte_identical=True, cross_split_overlap=0,
        legacy_sha256={**hashes, "accepted.jsonl": read_json(lock)["source_manifest_sha256"]},
        test_sha256={"test.jsonl": hashes["test.jsonl"], "accepted.jsonl": hashes["test.jsonl"]},
        legacy_split_hashes={s: identities[s] for s in ("train", "dev")}, new_split_hashes=identities)
    write_json(release / "summary.json", summary, overwrite=True)
    info = stage_test(root, release, lock, tmp_path / "vm", tmp_path / "packs")
    assert info["release_hashes"] == hashes
    identities["test"]["speech_manifest_hash"] = "0" * 64
    write_json(release / "summary.json", summary, overwrite=True)
    with pytest.raises(ValueError, match="provenance"):
        verified_release(root, release, lock)
    hashes["dev.jsonl"] = "0" * 64
    write_json(release / "summary.json", summary, overwrite=True)
    with pytest.raises(ValueError, match="SHA-256"):
        verified_release(root, release, lock)


def test_held_out_audio_and_unit_reuse_across_vms(tmp_path, extended_release, monkeypatch, benchmark_runtime):
    from direct_s2st import artifacts
    from direct_s2st.config import load_config
    from prepare_test import stage_test, prepare_test_units
    root, release, lock = extended_release
    original = file_hash(lock)
    local, packs = tmp_path / "vm", tmp_path / "packs"
    info = stage_test(root, release, lock, local, packs)
    directory = Path(info["directory"])
    manifest = directory / "test.jsonl"
    rows = read_jsonl(manifest)
    assert [r["pair_id"] for r in rows] == ["p2", "p3"]
    assert info["counts"] == {"train": 1, "dev": 1, "test": 2}
    assert info["accepted_sha256"] == file_hash(release / "accepted.jsonl")
    assert info["training_source_sha256"] == file_hash(tmp_path / "old/accepted.jsonl")
    assert info["manifest_hash"] == manifest_hash(rows)
    assert len(list(local.rglob("*.wav"))) == 4
    (root / "audio").rename(root / "unavailable")
    local.rename(tmp_path / "previous-vm")
    assert stage_test(root, release, lock, local, packs) == info
    assert read_jsonl(manifest) == rows
    assert file_hash(lock) == original
    monkeypatch.delenv("CORPUS_ROOT", raising=False)
    cfg = load_config(Path(benchmark_runtime.__file__).resolve().parents[2] / "configs/s2ut/prepare.yaml")
    data_lock = tmp_path / "data-lock.json"
    settings = dict(hubert_model=cfg["hubert"]["model"], hubert_revision=cfg["hubert"]["revision"],
                    hubert_layer=6, kmeans_clusters=100, kmeans_sha256=cfg["kmeans"]["sha256"],
                    kmeans_artifact=cfg["kmeans"]["artifact"], num_shards=128)
    write_json(data_lock, dict(target="reduced_units", unit_configuration=settings))
    extraction = importlib.import_module("direct_s2st.s2ut.extract_units")
    seen = []
    def extract(path):
        seen.append(str(path))
        return [1, 1, 3, 3, 2, 2, 1, 2, 1]
    monkeypatch.setattr(artifacts, "download_artifact", lambda *a, **k: None)
    monkeypatch.setattr(extraction, "extractor_from_config", lambda *a: extract)
    for _ in range(2):
        assert prepare_test_units(manifest, data_lock, directory / "units", tmp_path / "assets") == {"samples": 2}
    assert seen == [r["en_audio"] for r in rows]
    store = ArtifactStore(directory / "units")
    for r in rows:
        _, packet = store.get(r["pair_id"], dict(split="test", en_audio_hash=r["en_sha256"]))
        assert packet["reduced_units"].tolist() == [1, 3, 2, 1, 2, 1]
    settings["hubert_revision"] = "wrong"
    write_json(data_lock, dict(target="reduced_units", unit_configuration=settings), overwrite=True)
    with pytest.raises(ValueError, match="differs from training"):
        prepare_test_units(manifest, data_lock, directory / "units", tmp_path / "assets")


@pytest.mark.parametrize("mutation", ["train", "dev", "test", "missing", "duplicate", "training_leak"])
def test_native_three_way_registration_rejects_changes(extended_release, tmp_path, mutation):
    from alignment_transfer_s2ut.benchmark_data import import_corpus
    from prepare_test import verified_release
    root, release, _ = extended_release
    source = release / "accepted.jsonl"
    common = tmp_path / "native"
    summary = release / "summary.json"
    lock = import_corpus(source, root, common, summary=summary)
    marker = common / "dataset-lock.json"
    rows = read_jsonl(source)
    if mutation == "training_leak":
        lock["splits"]["test"]["pairs"] = 2
        write_json(marker, lock, overwrite=True)
    elif mutation == "duplicate":
        rows[-1] = rows[-2]
    elif mutation == "missing":
        rows.pop()
        write_json(summary, dict(read_json(summary), accepted_pairs=3, test=dict(accepted=1)), overwrite=True)
    else:
        next(row for row in rows if row["split"] == mutation)["en_text"] += " changed"
    write_jsonl(source, rows, overwrite=True)
    with pytest.raises(ValueError, match="registered manifest|duplicate|training lock"):
        verified_release(root, release, marker)


@pytest.mark.parametrize("native", [True, False])
def test_test_comparison_cli_and_cold_snapshot_restore(tmp_path, extended_release, final_tools, monkeypatch, native):
    from alignment_transfer_s2ut.benchmark_data import import_corpus
    from alignment_transfer_s2ut.colab_runtime import stage_session
    from prepare_test import stage_test
    tool, _ = final_tools
    root, release, lock = extended_release
    if native:
        source = release / "accepted.jsonl"
        records = read_jsonl(source)
        # A standard release can interleave splits in input order.
        write_jsonl(source, [records[i] for i in (0, 2, 1, 3)], overwrite=True)
        common = tmp_path / "native"
        import_corpus(source, root, common, summary=release / "summary.json")
        lock = common / "dataset-lock.json"
        assert read_jsonl(common / "test.jsonl") == []
        assert [r["pair_id"] for r in read_jsonl(common / "dev.jsonl")] == ["p1"]
    info = stage_test(root, release, lock, tmp_path / "vm", tmp_path / "packs")
    if native:
        assert info["train_dev_sha256"] == file_hash(tmp_path / "old/accepted.jsonl")
        assert info["training_source_sha256"] == info["accepted_sha256"] != info["test_sha256"]
    folder = Path(info["directory"])
    manifest = folder / "test.jsonl"
    rows = read_jsonl(manifest)
    config = tmp_path / "asr.yaml"
    config.write_text("model: fixture\nrevision: " + "a" * 40 + "\n", encoding="utf-8")
    out, backup = tmp_path / "comparison", tmp_path / "drive"
    command = [sys.executable, tool.__file__, "compare", "--training-lock", lock, "--manifest", manifest,
               "--split", "test", "--release", folder / "release.json", "--revision", "fixture",
               "--asr-config", config, "--asr-bleu", "--chrf", "--bootstrap", "--output", out]
    for method in ("baseline", "distillation"):
        directory = folder / method
        record, predictions = directory / "record.json", directory / "test-predictions.jsonl"
        write_json(record, dict(method=method, checkpoint_hash=method, checkpoint_updates=390000,
                   training_budget=400000, prepared=dict(data_lock=dict(common_dataset_lock_sha256=file_hash(lock)))))
        write_jsonl(predictions, [dict(pair_id=r["pair_id"], source_audio_hash=r["ja_sha256"], units=[1, 2],
                   en_audio=r["en_audio"], generated_audio_hash=r["en_sha256"], checkpoint_hash=method,
                   inference_beta=0, inference_config={"beam": 10}, backend="fairseq", vocoder_hash="fixed")
                   for r in reversed(rows)])
        values = iter(r["en_text"] for r in rows)
        monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
            pipeline=lambda *a, **kw: lambda *a, **kw: {"text": next(values)}))
        args = Namespace(manifest=manifest, predictions=predictions, split="test", asr_config=config,
                         device="cpu", output=directory)
        asr = tool.score_asr(args)
        assert asr["split"] == "test" and tool.score_asr(args) == asr
        command.extend(["--run", method, record, predictions, directory / "test-asr.json", "-", "-", "-"])
    command = list(map(str, command))
    assert stage_session(command, out, backup)["status"] == "COMPLETE"
    result = read_json(out / "comparison.json")
    assert result["samples"] == 2 and result["split"] == "test"
    assert result["training_corpus"]["source_manifest_sha256"] == info["training_source_sha256"]
    assert result["evaluation_corpus"]["accepted_sha256"] == info["accepted_sha256"]
    assert [m["checkpoint_sha256"] for m in result["models"]] == ["baseline", "distillation"]
    assert result["paired_bootstrap"][0]["resamples"] == 10000
    assert result["paired_bootstrap"][0]["ci95"] == [0, 0]
    assert not list(out.glob("dev-*"))
    out.rename(tmp_path / "interrupted")
    assert stage_session(command, out, backup, restore_only=True)["reused"]
    assert read_json(out / "comparison.json") == result
    assert len(read_jsonl(out / "test-pairs.jsonl")) == 4
    assert len(read_jsonl(out / "test-asr-pairs.jsonl")) == 2
    write_json(record, dict(read_json(record), checkpoint_hash="changed"), overwrite=True)
    with pytest.raises(ValueError, match="input/configuration changed"):
        stage_session(command, out, backup)
