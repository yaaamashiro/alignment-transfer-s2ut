"""CPU-only Cascade entry point, exact receipt import and Colab routing checks."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import pytest
from test_benchmark_colab import benchmark_runtime  # noqa: F401

from alignment_transfer_s2ut.data.manifest import manifest_hash
from alignment_transfer_s2ut.io import file_hash, read_json, read_jsonl, write_json, write_jsonl
from test_training_notebook import namespace, ROOT


@pytest.fixture
def cli(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    monkeypatch.delenv("S2ST_INPUT_MAP", raising=False)
    import cascade
    rows = []
    for i in range(4):
        wav = tmp_path / str(i)
        wav.write_bytes(bytes([i]))
        rows.append(dict(pair_id=str(i), split="test", ja_text="source " + str(i), en_text="a long English sentence " + str(i),
                         ja_audio=str(wav), en_audio=str(wav), ja_sha256=file_hash(wav), en_sha256=file_hash(wav)))
    manifest = tmp_path / "test.jsonl"
    write_jsonl(manifest, rows)
    config = ROOT / "configs/experiments/evaluation.yaml"

    def call(phase, *options):
        monkeypatch.setattr(sys, "argv", list(map(str, ["cascade.py", phase, "--manifest", manifest, "--split", "test",
                                                       "--output", tmp_path / phase, *options])))
        cascade.main()
        return tmp_path / phase / "predictions.jsonl"
    return cascade, call, rows, manifest, config


def test_cascade_partial_resume_failures_and_mixed_comparison(cli, tmp_path, monkeypatch):
    cas, call, rows, manifest, config = cli
    seen = []

    def recognize(path):
        seen.append(path.name)
        if len(seen) == 2:
            raise RuntimeError("interrupted")
        return "" if path.name == "0" else path.name

    def synth(text, path):
        if text == "2":
            raise ValueError("empty audio")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"audio")
    models = {"asr": recognize, "mt": lambda s: "" if s == "1" else s, "tts": synth,
              "metrics-asr": lambda p: rows[-1]["en_text"]}
    monkeypatch.setattr(cas, "load_model", lambda a: models[a.phase])
    monkeypatch.setattr(cas, "blaser", lambda *a: (lambda r, p: 3.2, {"mode": "speech"}))
    with pytest.raises(RuntimeError, match="interrupted"):
        call("asr")
    source = call("asr")
    assert seen == ["0", "1", "1", "2", "3"]
    mt = call("mt", "--upstream", source)
    tts = call("tts", "--upstream", mt)
    refs = tmp_path / "references.json"
    write_json(refs, {})
    asr = call("metrics-asr", "--upstream", tts, "--asr-config", config)
    bl = call("metrics-blaser", "--upstream", tts, "--references", refs)
    opts = ["--upstream", tts, "--asr", asr, "--asr-config", config, "--blaser", bl,
            "--references", refs, "--bleu", "--chrf", "--revision", "test"]
    call("compare", *opts)
    result = tmp_path / "compare/comparison.json"
    report = read_json(result)
    model = report["models"][0]
    metrics = model["metrics"]
    assert metrics["aux_bleu"] is metrics["unit_error_rate"] is None
    assert metrics["blaser"]["score"] is None and metrics["blaser"]["successful_only_score"] == 3.2
    assert metrics["blaser"]["successes"] == 1
    assert metrics["asr_bleu"]["samples"] == 4 and metrics["asr_bleu"]["failures"] == 3
    from sacrebleu.metrics import BLEU
    assert metrics["asr_bleu"]["score"] == BLEU(tokenize="13a").corpus_score(
        ["", "", "", rows[-1]["en_text"]], [[r["en_text"] for r in rows]]).score
    assert [p["error"] for p in read_jsonl(tts)[:3]] == ["empty_asr", "empty_mt", "tts: empty audio"]
    s2ut = tmp_path / "s2ut.json"
    model["method"] = "baseline"
    write_json(s2ut, report)
    call("compare", *opts, "--s2ut", s2ut)
    assert [m["method"] for m in read_json(result)["models"]] == ["cascade-kokoro", "baseline"]
    report["sample_ids"].reverse()
    write_json(s2ut, report, overwrite=True)
    with pytest.raises(ValueError, match="sample_ids"):
        call("compare", *opts, "--s2ut", s2ut)
    with pytest.raises(ValueError, match="evaluation inputs"):
        call("compare", *opts, "--asr-config", refs)
    write_jsonl(tts, list(reversed(read_jsonl(tts))), overwrite=True)
    with pytest.raises(ValueError, match="order"):
        call("compare", *opts)
    Path(rows[0]["ja_audio"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        call("asr")


def test_import_archived_receipts_without_models(cli, tmp_path, monkeypatch):
    cas, call, rows, manifest, config = cli
    ids = [r["pair_id"] for r in rows]
    preds = [dict(pair_id=k, asr_ja_text=k, mt_en_text=k) for k in ids]
    pins = {}
    legacy = tmp_path / "old"
    upstream = None
    for phase in ("asr", "mt", "tts", "metrics-asr", "metrics-blaser", "metrics-compare"):
        folder = tmp_path / ("old-" + phase) / "0001"
        folder.mkdir(parents=True)
        files = {"stage-complete.json": b"{}"}
        if phase in ("asr", "mt", "tts"):
            files["predictions.jsonl"] = b"".join(json.dumps(p).encode() + b"\n" for p in preds)
            if phase == "tts":
                files.update({"audio/" + k + ".wav": b"wav" for k in ids})
        else:
            identity = dict(system=cas.SYSTEM, manifest_hash=manifest_hash(rows), predictions_hash=upstream,
                            asr_config_hash=file_hash(config))
            if phase == "metrics-asr":
                files["asr.json"] = json.dumps(dict(identity=identity, asr_hypotheses=dict.fromkeys(ids, ""),
                                                    failed_ids=[])).encode()
            elif phase == "metrics-blaser":
                files["blaser.json"] = json.dumps(dict(identity=identity, rows=[dict(pair_id=k, score=2.) for k in ids],
                                                       failed_ids=[], policy={})).encode()
            else:
                files["comparison.csv"] = b"method,asr_bleu,blaser\ncascade-kokoro,0,2\n"
        with zipfile.ZipFile(folder / "snapshot.zip", "w") as archive:
            for name, payload in files.items():
                archive.writestr(name, payload)
        hashes = {k: hashlib.sha256(v).hexdigest() for k,v in files.items()}
        write_json(folder / "snapshot.json", dict(files=hashes, zip_sha256=file_hash(folder / "snapshot.zip"),
                   identity=dict(command=["--manifest", "data"], inputs={"data": file_hash(manifest), "input": upstream})))
        pins[phase] = [file_hash(folder / "snapshot.json")]
        upstream = hashes.get("predictions.jsonl", upstream)
    monkeypatch.setattr(cas, "LEGACY", pins)
    opts = ["--legacy", legacy, "--asr-config", config, "--bleu", "--include-blaser"]
    call("compare", *opts)
    result = tmp_path / "compare/comparison.json"
    sha = file_hash(result)
    call("compare", *opts)
    assert file_hash(result) == sha
    (folder / "snapshot.zip").write_bytes(b"changed")
    with pytest.raises(ValueError, match="ZIP hash"):
        call("compare", *opts)


@pytest.mark.parametrize("split", ["dev", "test"])
def test_cascade_alone_skips_s2ut_and_isolates_environments(tmp_path, monkeypatch, split):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import cascade_colab as colab
    cells, ns = namespace(tmp_path, "evaluate")
    assert ns["EVALUATE_CASCADE"] is False
    ns.update(EVALUATE_S2UT=False, EVALUATE_CASCADE=True, EVALUATION_SPLIT=split,
              corpus_common=lambda **kw: None, corpus_stage_audio=lambda: None,
              test_root=tmp_path, test_release=tmp_path, execute_json=lambda *a, **kw: dict(directory=str(tmp_path)),
              run=lambda name, *a, **kw: assert_manifest(name))
    def assert_manifest(name):
        assert name == "full-manifest"
    monkeypatch.setenv("PYTHONPATH", "wrong")
    for key in ("restore-inputs", "registration", "restore-speech-artifacts", "restore-models", "evaluate"):
        exec(cells[key], ns)
    monkeypatch.setattr(colab, "checkout", lambda *a: tmp_path)
    monkeypatch.setattr(colab, "Path", lambda path: Path(str(path).replace("/content/", tmp_path.as_posix() + "/")))
    for name in ("cascade-asr-mt", "cascade-kokoro"):
        python = tmp_path / (name + "-venv/bin/python")
        python.parent.mkdir(parents=True)
        python.touch()
    stages, commands = [], []
    def execute(*cmd, **kw):
        assert generate or "sources" in cmd
        commands.append(cmd)
        if "sources" in cmd:
            assert split == "dev"
            return
        assert "PYTHONPATH" not in kw["env"]
        return type("Result", (), {"stdout": "1"})
    def stage(name, script, *args, **kw):
        stages.append(name)
        if args[0] != "compare":
            assert kw["restore_only"] is (not generate)
        assert split in name and "cascade" in name
        assert args[args.index("--split")+1] == split
    for generate in (True, False):
        stages.clear()
        colab.evaluate(execute, stage, python=sys.executable, root=tmp_path, persistent=tmp_path, scope=split, split=split,
                       manifest=tmp_path / "manifest", config="cfg", revision="sha", s2ut=None, bleu=True,
                       chrf=True, use_blaser=True, sonar="sonar", references="refs", generate=generate, selection="all")
        assert stages[-1].endswith("compare-all") and len(stages) == 6
    install = ("apt-get", "install", "-y", "espeak-ng", "build-essential", "cmake")
    assert commands.index(install) < commands.index(("espeak-ng", "--version"))


def test_isolated_cascade_snapshot_cold_resume(cli, tmp_path, monkeypatch, benchmark_runtime):
    from alignment_transfer_s2ut.colab_runtime import stage_session
    cas, call, rows, manifest, config = cli
    monkeypatch.setattr(cas, "load_model", lambda a: lambda path: "")
    source = call("asr")
    work, backup = tmp_path / "worker", tmp_path / "drive"
    command = list(map(str, [sys.executable, "-I", cas.__file__, "mt", "--split", "test",
                            "--upstream", source, "--manifest", manifest, "--output", work]))
    assert stage_session(command, work, backup)["status"] == "COMPLETE"
    saved = read_jsonl(work / "predictions.jsonl")
    assert len(saved) == 4 and all(p["error"] == "empty_asr" for p in saved)
    work.rename(tmp_path / "previous")
    assert stage_session(command, work, backup, restore_only=True)["reused"]
    assert read_jsonl(work / "predictions.jsonl") == saved
    write_jsonl(manifest, rows[:2], overwrite=True)
    with pytest.raises(ValueError, match="input/configuration changed"):
        stage_session(command, work, backup, restore_only=True)


def test_legacy_notebook_never_runs_inference(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import cascade_colab as colab
    cells, ns = namespace(tmp_path, "evaluate")
    ns.update(EVALUATE_S2UT=False, EVALUATE_CASCADE=True, REPO=ROOT, test_dir=tmp_path,
              test_info={"scope": colab.ARCHIVED_TEST}, PERSISTENT=str(tmp_path / "experiment-001"),
              execute=lambda *a, **kw: pytest.fail("unexpected inference or installation"))
    def stage(name, script, *args, output):
        assert args[0] == "compare" and "--legacy" in args and "--s2ut" not in args
        assert str(args[args.index("--legacy") + 1]).endswith("cascade-kokoro-" + colab.ARCHIVED_TEST)
        write_json(output / "comparison.json", {"samples": 1, "models": [
            {"method": "cascade-kokoro", "failures": 0,
             "metrics": dict.fromkeys(["asr_bleu", "asr_chrf", "blaser", "aux_bleu", "unit_error_rate"])}]})
    ns["final_stage"] = stage
    from types import ModuleType
    display = ModuleType("IPython.display")
    display.Markdown = str
    display.display = lambda *a: None
    monkeypatch.setitem(sys.modules, "IPython.display", display)
    exec(cells["cascade"], ns)
    assert "combined" in ns


def test_checkout_with_real_notebook_logger(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import cascade_colab as colab
    cells, ns = namespace(tmp_path, "evaluate")
    exec(cells["process-logging"], ns)
    ns.update(LOGS=tmp_path / "logs", RELEASE_RECORD={"test": True})
    execute = ns["execute"]
    origin = tmp_path / "origin"
    execute("git", "init", origin)
    execute("git", "-C", origin, "-c", "user.name=Local", "-c", "user.email=test@example.org",
            "commit", "--allow-empty", "-m", "fixture")
    revision = (origin / ".git/logs/HEAD").read_text().split()[1]
    target = tmp_path / "checkout"
    assert colab.checkout(execute, str(target), str(origin), revision) == target
    assert colab.checkout(execute, str(target), str(origin), revision) == target
    with pytest.raises(ValueError, match="revision"):
        colab.checkout(execute, str(target), str(origin), "HEAD")
    (target / "untracked").touch()
    with pytest.raises(ValueError, match="dirty"):
        colab.checkout(execute, str(target), str(origin), revision)


def test_dev_manifest_restore_without_prepared_data(tmp_path, benchmark_runtime):
    from alignment_transfer_s2ut.colab_runtime import stage_session, identity_for
    from alignment_transfer_s2ut.io import digest
    cells, ns = namespace(tmp_path, "evaluate")
    work, backup = tmp_path / "manifest", tmp_path / "backup"
    prepared = tmp_path / "fairseq"
    ns.update(EVALUATE_S2UT=False, EVALUATE_CASCADE=True, EVALUATION_SPLIT="dev",
              MANIFEST=work / "manifest.jsonl", COMMON=tmp_path / "common", PREPARED=prepared)

    def restore(name, module, *args, restore_only):
        assert name == "full-manifest" and restore_only
        command = list(map(str, [sys.executable, "-m", module, *args]))
        prepared.mkdir()
        write_json(prepared / "data-lock.json", {"example": True})
        identity = identity_for(command, work)
        frozen = tmp_path / "frozen"
        write_jsonl(frozen / "manifest.jsonl", [{"pair_id": "dev1", "split": "dev"}])
        write_json(frozen / "stage-complete.json", {"identity": digest(identity)})
        benchmark_runtime.publish_packed(frozen, backup, identity, 1)
        prepared.rename(tmp_path / "previous-vm")
        assert stage_session(command, work, backup, restore_only=True)["reused"]

    ns["run"] = restore
    exec(cells["restore-speech-artifacts"], ns)
    assert not prepared.exists()
    assert read_jsonl(ns["MANIFEST"])[0]["pair_id"] == "dev1"


def test_cascade_cpu_restore_does_not_start_sonar_or_require_cuda(tmp_path):
    cells, ns = namespace(tmp_path, "evaluate")
    commands = []
    ns.update(EVALUATE_S2UT=False, EVALUATE_CASCADE=True, GENERATE_WAVEFORMS=False,
              execute=lambda *cmd, **kw: commands.append(cmd), final_stage=lambda *a, **kw: commands.append(kw))
    exec(cells["preflight"], ns)
    python = tmp_path / "alignment-sonar-venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    exec(cells["evaluate"].replace("/content/", tmp_path.as_posix() + "/"), ns)
    ns["prepare_sonar"]("dev", [], restore_only=True)
    assert len(commands) == 2
    assert "--cuda" not in commands[0]
    assert commands[1]["restore_only"] is True


def test_restore_recreates_only_missing_interpreters(tmp_path, monkeypatch, benchmark_runtime):
    import os
    import shutil
    import venv
    from alignment_transfer_s2ut.colab_runtime import identity_for, stage_session
    from alignment_transfer_s2ut.io import digest
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import cascade_colab as colab

    cells, ns = namespace(tmp_path, "evaluate")
    ns.update(EVALUATE_S2UT=False, EVALUATE_CASCADE=True, GENERATE_WAVEFORMS=False)
    content = tmp_path / "content"
    monkeypatch.setattr(colab, "Path", lambda path: content / Path(path).relative_to("/content"))
    monkeypatch.setattr(colab, "checkout", lambda *a: content / a[1])

    def create(root):
        venv.EnvBuilder(symlinks=os.name != "nt").create(root)
        if os.name == "nt":
            (root / "bin").mkdir()
            shutil.copyfile(root / "Scripts/python.exe", root / "bin/python")

    roots = [content / (name + "-venv") for name in ("cascade-asr-mt", "cascade-kokoro", "alignment-sonar")]
    jobs = []
    for i, root in enumerate(roots):
        create(root)
        work, backup = tmp_path / f"work{i}", tmp_path / f"backup{i}"
        script = ROOT / "tools" / ("final_blaser.py" if i == 2 else "cascade.py")
        command = list(map(str, [root / "bin/python", script, "--output", work]))
        identity = identity_for(command, work)
        assert str((root / "bin/python").resolve()) in identity["inputs"]
        frozen = tmp_path / f"frozen{i}"
        write_json(frozen / "stage-complete.json", {"identity": digest(identity)})
        write_json(frozen / "result.json", {"id": i})
        benchmark_runtime.publish_packed(frozen, backup, identity, 1)
        root.rename(tmp_path / f"old{i}")
        assert not Path(command[0]).exists()
        with pytest.raises(ValueError, match="input/configuration changed"):
            stage_session(command, work, backup, restore_only=True)
        jobs.append((command, work, backup))

    def execute(*cmd, **kwargs):
        assert cmd[:3] == ("uv", "venv", "--python")
        assert str(cmd[3]) == ("3.12" if cmd[-1] in roots[:2] else str(ns["PYTHON"]))
        create(cmd[-1])

    ns.update(execute=execute, final_stage=lambda *a, **kw: None)
    exec(cells["evaluate"].replace("/content/", content.as_posix() + "/"), ns)
    _, _, asr, tts = colab.setup(execute, generate=False)
    sonar, _ = ns["prepare_sonar"]("dev", [], restore_only=True)
    for i, (python, (cmd, work, backup)) in enumerate(zip([asr, tts, sonar], jobs)):
        assert python.is_file() and str(python) == cmd[0]
        assert stage_session(cmd, work, backup, restore_only=True)["reused"]
        assert read_json(work / "result.json") == {"id": i}
    # Replacing the executable must still fail, even with a verified local output.
    sonar.rename(sonar.with_name("old-python"))
    sonar.write_bytes(b"changed")
    with pytest.raises(ValueError, match="input/configuration changed"):
        stage_session(cmd, work, backup, restore_only=True)


def test_existing_three_systems_restore_without_gpu(tmp_path, monkeypatch):
    from types import ModuleType
    display = ModuleType("IPython.display")
    display.Markdown = str
    display.display = lambda *a: None
    monkeypatch.setitem(sys.modules, "IPython.display", display)
    cells, ns = namespace(tmp_path, "evaluate")
    exec(cells["helpers"], ns)
    scope = "test-43ec0be4e510877df2e3"
    ns.update(EVALUATE_CASCADE=True, EVALUATE_S2UT=True, GENERATE_WAVEFORMS=False,
              PAIRED_BOOTSTRAP=True, REPO=ROOT, RESEARCH_ROOT=tmp_path / "research",
              TRANSFER_SUFFIX="-run-transfer-fixed-v2",
              PERSISTENT=str(tmp_path / "experiment-001"), test_info=dict(scope=scope,
              directory=str(tmp_path / "test"), training_lock_sha256="lock"),
              baseline={"prepared": {"data_lock": {"common_dataset_lock_sha256": "lock"}}},
              RESEARCH_CONDITIONS=[("distillation", "KL", True)])
    python = tmp_path / "alignment-sonar-venv/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    restored, reports = [], {}
    read_text = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda p, **kw: reports[p] if p in reports else read_text(p, **kw))

    def execute(*cmd, **kw):
        assert "alignment_transfer_s2ut.environment" in cmd and "--cuda" not in cmd

    def run(name, module, *args, **kw):
        if args[0] == "infer":
            assert kw["restore_only"] and not kw["gpu"]
            restored.append("infer")

    def stage(name, script, *args, output, **kw):
        if args[0] != "compare":
            assert kw["restore_only"]
            restored.append(script if script == "final_blaser.py" else args[0])
            return
        methods = ["baseline", "distillation"]
        if script == "cascade.py":
            assert "--legacy" in args and "--s2ut" in args
            methods.insert(0, "cascade-kokoro")
        reports[output / "comparison.json"] = json.dumps(dict(samples=1378, paired_bootstrap=[], models=[
            dict(method=m, failures=0, metrics=dict.fromkeys(
                ["asr_bleu", "asr_chrf", "blaser", "aux_bleu", "unit_error_rate"])) for m in methods]))

    ns.update(execute=execute, run=run, final_stage=stage)
    monkeypatch.delenv("S2ST_INPUT_MAP", raising=False)
    for key in ("preflight", "restore-speech-artifacts", "evaluate", "cascade"):
        exec(cells[key].replace("/content/", tmp_path.as_posix() + "/"), ns)
    assert restored == ["units"] + ["infer", "asr", "aux"] * 2 + ["final_blaser.py"] * 3
    assert len(ns["combined"]["models"]) == 3
