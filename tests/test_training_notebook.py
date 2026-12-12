"""Execute the primary training/evaluation notebook entry points without GPUs."""
import ast
import json
from pathlib import Path
from types import ModuleType

import pytest

from alignment_transfer_s2ut.io import write_json
from test_notebook_commands import validate_command

ROOT = Path(__file__).resolve().parents[1]


def cells(name):
    notebook = json.loads((ROOT / f"notebooks/colab/{name}.ipynb").read_text(encoding="utf-8"))
    return {c["id"]: "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"}


def namespace(tmp_path, name):
    source = cells(name)
    ns = {"Path": Path, "json": json}
    exec(source["settings"], ns)
    exec(source["paths"], ns)
    ns.update(ROOT=str(tmp_path), PERSISTENT=str(tmp_path / "drive"), LOGS=tmp_path / "logs",
              config={"teacher_source_manifest": str(tmp_path / "original.jsonl")})
    ns["log_event"] = lambda *a, **kw: None
    return source, ns


def test_primary_notebooks_have_canonical_logging_and_no_raw_subprocesses():
    canonical = ast.parse((ROOT / "src/alignment_transfer_s2ut/process_logging.py").read_text(encoding="utf-8"))
    expected = {n.name: ast.dump(n) for n in canonical.body if isinstance(n, ast.FunctionDef)}
    for name in ("training", "evaluate"):
        source = cells(name)
        actual = {n.name: ast.dump(n) for n in ast.parse(source["process-logging"]).body if isinstance(n, ast.FunctionDef)}
        assert all(actual[key] == value for key, value in expected.items())
        for identity, code in source.items():
            if identity == "process-logging":
                continue
            for node in ast.walk(ast.parse(code)):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    assert not (isinstance(node.func.value, ast.Name) and node.func.value.id == "subprocess")


def test_primary_notebooks_share_the_alignment_revision(tmp_path):
    revisions = [namespace(tmp_path, name)[1]["REPO_REVISION"] for name in ("training", "evaluate")]
    assert len(revisions[0]) == 40 and revisions[0] == revisions[1]


def test_pilot_display_reads_schema_v2_loss_fields(tmp_path, capsys):
    display_cell = next(code for code in cells("training").values() if "alignment-train.jsonl" in code)
    loop = next(node for node in ast.walk(ast.parse(display_cell)) if isinstance(node, ast.For)
                and isinstance(node.iter, ast.Name) and node.iter.id == "folders")
    row = {"step": 300, "train/unit_ce_nats": 1.8, "train/optimization_loss_nats": 2.7,
           "train/total_loss": 999.0}
    (tmp_path / "alignment-train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    code = compile(ast.Module(body=[loop], type_ignores=[]), "pilot-display", "exec")
    exec(code, dict(folders=[tmp_path], json=json, curves=tmp_path,
                    Image=lambda **kwargs: None, display=lambda image: None))
    output = capsys.readouterr().out
    assert "'train/unit_ce_nats': 1.8" in output and "'train/optimization_loss_nats': 2.7" in output
    assert "train/total_loss" not in output


def test_transfer_id_isolates_transfer_paths_and_reuses_original_inputs(tmp_path):
    changed = []
    for name in ("training", "evaluate"):
        source, ns = namespace(tmp_path, name)
        exec(source["paths"], ns)
        original = {key: ns[key] for key in ("ROOT", "PERSISTENT", "BACKUP", "PREPARED", "BASELINE")}
        research = ns["RESEARCH_ROOT"]
        ns["TRANSFER_EXPERIMENT_ID"] = "top-p-95"
        exec(source["paths"], ns)
        assert {key: ns[key] for key in original} == original
        assert ns["RESEARCH_ROOT"] != research and ns["RESEARCH_ROOT"].name.endswith("-run-top-p-95")
        changed.append(ns["RESEARCH_ROOT"])
    assert changed[0] == changed[1]


def test_fixed_kl_run_reuses_original_calibration_paths(tmp_path):
    source, ns = namespace(tmp_path, "training")
    ns["TRANSFER_EXPERIMENT_ID"] = "transfer-main-v1"
    exec(source["paths"], ns)
    old = {key: ns[key] for key in ("CALIBRATION", "TOPP_REPORT", "BASELINE", "PREPARED", "MANIFEST")}
    old_root = ns["RESEARCH_ROOT"]
    ns.update(TRANSFER_EXPERIMENT_ID="transfer-lambda1-v1", CALIBRATION_EXPERIMENT_ID="transfer-main-v1")
    exec(source["paths"], ns)
    assert {key: ns[key] for key in old} == old
    assert ns["RESEARCH_ROOT"] != old_root and ns["REUSE_CALIBRATION"]
    assert ns["TRANSFER_KL_LAMBDA"] == 1.
    assert ns["TRANSFER_MASK_LAMBDA"] == 10.


@pytest.mark.parametrize("phase,target", [("save", 2), ("resume", 4)])
def test_training_recovery_check_routes_one_native_condition(tmp_path, phase, target):
    source, ns = namespace(tmp_path, "training")
    assert ns["TRANSFER_PILOT_UPDATES"] == 20000
    assert ns["TRANSFER_DIAGNOSTIC_STEPS"] == [1000, 5000, 10000, 20000]
    ns.update(PREPARE_AUDIO_PACKS=False, TRANSFER_RECOVERY_CHECK=phase, MASK_TOP_P=.8,
              RESEARCH_ROOT=tmp_path / "research", CALIBRATION=tmp_path / "calibration.json",
              TEACHER_ROOT=tmp_path / "teacher", RESEARCH_CONDITIONS=[("distillation", "KL", True)])
    write_json(ns["CALIBRATION"], {})
    calls = []

    def execute_json(*args, **kw):
        calls.append(args)
        if args[1] == "-m":
            return {"training_budget": 400000, "initialization": "fresh", "selection_policy": {}, "contract_hash": "fixture",
                    "transfer": {"calibration_hash": "fixture", "coefficient_policy": {}}}
        assert args[2] == "recovery" and args[args.index("--phase") + 1] == phase
        return {"target": target}

    def run(name, module, *args, **kw):
        calls.append(args)
        assert module == "alignment_transfer_s2ut.benchmark" and args[0] == "train"
        assert args[args.index("--stop-after-update") + 1] == target
        assert "--max-update" not in args
        validate_command(module, args)

    ns.update(execute_json=execute_json, run=run)
    exec(source["transfer-training"], ns)
    assert len(calls) == 4 and calls[-1][-1] == "--report" and ns["PILOT_RESULTS"] == []


def test_training_cpu_pack_mode_skips_all_model_training(tmp_path):
    source, ns = namespace(tmp_path, "training")
    ns.update(NEED_TEACHER=True, NEED_TEXT=True, RUN_BASELINE=True, RUN_T2TT=True, RUN_NATIVE_SMOKE_TEST=True)
    calls = []
    ns.update(execute=lambda *a, **kw: calls.append(a), execute_json=lambda *a, **kw: calls.append(a))
    for identity in ("text-paths", "text-input", "text-train", "text-restore", "text-evaluate",
                     "text-examples", "baseline", "registration", "speech-artifacts", "teacher-paths",
                     "teacher-extraction", "teacher-projection", "calibration", "transfer-training",
                     "register-transfers", "layer-diagnostics"):
        exec(source[identity], ns)
    assert calls == []
    exec(source["preflight"], ns)
    assert len(calls) == 1 and calls[0][2].endswith(".environment") and "--cuda" not in calls[0]


@pytest.mark.parametrize('workers', [1, 2, 4])
def test_audio_pack_workers_reach_only_cpu_publication(tmp_path, monkeypatch, workers):
    source, ns = namespace(tmp_path, 'training')
    monkeypatch.setenv('S2ST_INPUT_MAP', '')
    ns.update(AUDIO_PACK_WORKERS=workers, CORPUS_ROOT=tmp_path/'corpus')
    calls = []
    def execute_json(*args, **kw):
        validate_command(args[2], args[3:])
        calls.append(list(map(str, args)))
        return {'input_map': str(tmp_path/'input-map.json')}
    ns['execute_json'] = execute_json
    exec(source['helpers'], ns)
    ns['corpus_stage_audio'](create=True)
    assert calls[-1][calls[-1].index('--audio-pack-workers') + 1] == str(workers)
    assert '--create-audio' in calls[-1]
    assert '--stream-audio' not in calls[-1]
    ns['corpus_stage_audio'](create=False)
    assert '--audio-pack-workers' not in calls[-1] and '--create-audio' not in calls[-1]
    assert '--stream-audio' in calls[-1]


def test_primary_notebooks_install_the_tested_audio_pack_runtime():
    from alignment_transfer_s2ut.colab_runtime import BENCHMARK_RUNTIME_REVISION
    for name in ('training', 'evaluate'):
        ns = {'Path': Path}
        exec(cells(name)['settings'], ns)
        exec(cells(name)['paths'], ns)
        assert ns['BENCHMARK_RUNTIME_REVISION'] == BENCHMARK_RUNTIME_REVISION


@pytest.mark.parametrize("tokenizer", ["character", "sentencepiece"])
def test_training_text_stage_preserves_its_independent_paths_and_commands(tmp_path, tokenizer):
    source, ns = namespace(tmp_path, "training")
    ns.update(PREPARE_AUDIO_PACKS=False, NEED_TEXT=True, T2TT_TOKENIZER=tokenizer,
              T2TT_SOURCE_MANIFEST_OVERRIDE=str(tmp_path / "text.jsonl"), RUN_T2TT=True)
    exec(source["text-paths"], ns)
    calls = []
    def execute(*args, **kw):
        args = list(map(str, args))
        validate_command(args[2], args[3:])
        calls.append(args)
    ns["execute"] = execute
    exec(source["text-train"], ns)
    cmd = calls[0]
    start = cmd.index("alignment_transfer_s2ut.train_t2tt")
    validate_command(cmd[start], cmd[start + 1:])
    assert cmd[cmd.index("--tokenizer") + 1] == tokenizer
    assert ns["TEXT_ROOT"].name == ns["T2TT_RUN_ID"]
    assert str(ns["TEXT_WORK"]) != str(ns["RESTORED"])


@pytest.mark.parametrize("include_transfer", [False, True])
@pytest.mark.parametrize("split", ["dev", "test"])
def test_evaluation_restores_models_and_scores_without_training(tmp_path, monkeypatch, include_transfer, split):
    source, ns = namespace(tmp_path, "evaluate")
    calls = []
    ns["RESEARCH_ROOT"] = tmp_path / "research"
    ns["BASELINE"] = tmp_path / "baseline.json"
    ns["MANIFEST"] = tmp_path / "manifest.jsonl"
    assert ns["EVALUATION_SPLIT"] == "test"
    ns.update(EVALUATION_SPLIT=split, BLASER=False, PAIRED_BOOTSTRAP=include_transfer,
              test_info={"scope": "test-a", "training_lock_sha256": "fixture", "directory": str(tmp_path / "test-a")},
              baseline={"prepared": {"data_lock": {"common_dataset_lock_sha256": "fixture"}}})
    for name in ("DISTILLATION", "ANNEALED_DISTILLATION", "MASK_DISTILLATION"):
        ns["COMPARE_" + name] = include_transfer
    def execute_json(*args, **kw):
        validate_command(args[2], args[3:])
        calls.append(list(map(str, args)))
        folder = Path(args[args.index("--work") + 1])
        (folder / "checkpoints").mkdir(parents=True)
        (folder / "checkpoints/checkpoint_best.pt").touch()
        return {"status": "RESTORED"}
    def run(name, module, *args, **kw):
        validate_command(module, args)
        if module == "alignment_transfer_s2ut.benchmark" and args[0] == "compare":
            assert len(args[1:args.index("--output")]) >= 2
        calls.append(["python", "-m", module, *map(str, args)])
        if module == "alignment_transfer_s2ut.evaluate":
            write_json(Path(args[args.index("--output") + 1]), {"unit_error_rate": .2, "asr_bleu": None})
    def final_stage(name, script, *args, output, restore_only=False):
        assert not restore_only
        calls.append([name, script, *args])
        if script == "prepare_test.py":
            assert split == "test" and args[0] == "units" and output == tmp_path / "test-a/units"
            return
        assert args[args.index("--split") + 1] == split
        assert split in name
        if args[0] == "compare":
            assert ("--release" in args) == (split == "test")
            assert "--asr-bleu" in args and "--chrf" in args
            assert ("--bootstrap" in args) == include_transfer
            write_json(output / "comparison.json", {"models": [], "paired_bootstrap": [], "samples": 1453})
    display = ModuleType("IPython.display")
    display.Markdown = str
    display.display = lambda *a: None
    monkeypatch.setitem(__import__("sys").modules, "IPython.display", display)
    exec(source["helpers"], ns)
    ns.update(execute_json=execute_json, run=run, final_stage=final_stage)
    monkeypatch.delenv("S2ST_INPUT_MAP", raising=False)
    exec(source["restore-speech-artifacts"], ns)
    exec(source["restore-models"], ns)
    exec(source["evaluate"], ns)
    assert len([c for c in calls if c[2:4] == ["alignment_transfer_s2ut.colab_runtime", "restore-training"]]) == (3 if include_transfer else 0)
    assert len([c for c in calls if c[2:4] == ["alignment_transfer_s2ut.benchmark", "infer"]]) == (4 if include_transfer else 1)
    for action in ("asr", "aux"):
        assert len([c for c in calls if c[1:3] == ["final_evaluation.py", action]]) == (4 if include_transfer else 1)
    for call in calls:
        if call[2:4] == ["alignment_transfer_s2ut.benchmark", "infer"]:
            assert call[call.index("--output") + 1].endswith(split + "-predictions.jsonl")
        if split == "test":
            assert "alignment_transfer_s2ut.benchmark_data" not in call
    assert not any(c[2:4] == ["alignment_transfer_s2ut.benchmark", "train"] for c in calls)
    assert not any("alignment_transfer_s2ut.train_t2tt" in c for c in calls)


def test_audio_metric_requires_a_completed_waveform_stage_when_generation_is_off(tmp_path):
    source, ns = namespace(tmp_path, "evaluate")
    ns["EVALUATION_SPLIT"] = "dev"
    exec(source["helpers"], ns)
    calls = []
    ns.update(GENERATE_WAVEFORMS=False, corpus_common=lambda **kw: calls.append("common"),
              corpus_stage_audio=lambda: calls.append("audio"), corpus_prepare=lambda **kw: calls.append("data"),
              corpus_baseline=lambda **kw: calls.append("baseline"))
    with pytest.raises(ValueError, match="no completed waveform stage"):
        exec(source["restore-inputs"], ns)
    assert not calls
    stage = Path(ns["PERSISTENT"]) / "stages/baseline-infer/snapshot-001/snapshot.json"
    write_json(stage, {"identity": {"command": ["--vocoder-config"]}, "files": {"stage-complete.json": "verified-later"}})
    exec(source["restore-inputs"], ns)
    assert calls == ["common", "audio", "data", "baseline"]
    assert ns["final_inference_paths"]("baseline", True)[1] == "baseline-infer"


@pytest.mark.parametrize("extended", [False, True])
def test_default_test_requires_release_and_restores_training_only(tmp_path, monkeypatch, extended):
    source, ns = namespace(tmp_path, "evaluate")
    assert ns["EVALUATION_SPLIT"] == "test"
    cfg = dict(corpus_root=str(tmp_path / "old"), accepted_manifest=str(tmp_path / "old/accepted.jsonl"))
    ns.update(execute_json=lambda *a, **kw: cfg, execute=lambda *a, **kw: None)
    root = tmp_path / ("new" if extended else "old")
    if extended:
        cfg["test_corpus_root"] = str(root)
    with pytest.raises(FileNotFoundError, match="Test requires"):
        exec(source["input-settings"], ns)
    release = root / "manifests/releases"
    release.mkdir(parents=True)
    for name in ("accepted.jsonl", "summary.json"):
        (release / name).touch()
    monkeypatch.setenv("S2ST_INPUT_MAP", "old")
    exec(source["input-settings"], ns)
    calls = []
    def capture(*args, **kwargs):
        assert kwargs["name"] == "verify-and-stage-test"
        assert args[args.index("--root") + 1] == root
        assert args[args.index("--release") + 1] == release
        calls.append("test")
        return {"scope": "test-a"}
    ns.update(execute_json=capture, COMMON=tmp_path / "common",
              corpus_common=lambda **kw: calls.append(kw),
              corpus_stage_audio=lambda: None, corpus_prepare=lambda **kw: calls.append(kw),
              corpus_baseline=lambda **kw: calls.append(kw))
    exec(source["restore-inputs"], ns)
    assert calls == [{"restore_only": True}, "test", {"restore_only": True}, {"restore_only": True}]


def test_evaluation_preprocessing_is_restore_only(tmp_path):
    source, ns = namespace(tmp_path, "evaluate")
    ns["EVALUATION_SPLIT"] = "dev"
    calls = []
    ns.update(corpus_common=lambda **kw: calls.append(kw),
              corpus_stage_audio=lambda: None, corpus_prepare=lambda **kw: calls.append(kw),
              corpus_baseline=lambda **kw: calls.append(kw))
    exec(source["restore-inputs"], ns)
    assert calls == [{"restore_only": True}] * 3


@pytest.mark.parametrize("mode", ["pilot", "full"])
def test_training_routes_teacher_and_all_transfer_conditions_to_the_same_inputs(tmp_path, mode):
    source, ns = namespace(tmp_path, "training")
    ns.update(PREPARE_AUDIO_PACKS=False, NEED_TEACHER=True, NEED_TEXT=True,
              RUN_TEACHER_ARTIFACTS=True,
              RUN_DISTILLATION=True, RUN_ANNEALED_DISTILLATION=True, RUN_MASK_DISTILLATION=True,
              MASK_TOP_P=.8, BASELINE=tmp_path / "baseline.json", MANIFEST=tmp_path / "speech.jsonl",
              BACKBONE_CONFIG=tmp_path / "backbone.json", T2TT_SOURCE_MANIFEST_OVERRIDE="",
              TRANSFER_RUN_MODE=mode, TRANSFER_ONLINE_BLEU=False,
              TRANSFER_PILOT_UPDATES=5, TRANSFER_DIAGNOSTIC_STEPS=[1, 5],
              RESEARCH_ROOT=tmp_path / "research")
    exec(source["text-paths"], ns)
    ns["TEXT_BACKUP"] = tmp_path / "text-backup"
    ns["TEXT_DEV_METRICS"] = tmp_path / "dev-text.json"
    ns["status"] = {"checkpoint_hash": "fixture"}
    write_json(ns["TEXT_DEV_METRICS"], ns["status"])
    marker = ns["TEXT_BACKUP"] / "complete/snapshot.json"
    write_json(marker, {"complete": True})
    exec(source["teacher-paths"], ns)
    ns["CALIBRATION"] = tmp_path / "calibration.json"
    write_json(ns["CALIBRATION"], {"fixture": True})
    calls = []
    def execute_json(*args, **kw):
        if args[2] == "registration-status":
            assert args[args.index("--contract") + 1] == "native-fixture"
            if args[args.index("--method") + 1] == "annealed_distillation":
                return {"status": "PILOT_PAUSED", "durable_updates": 1000, "training_budget": 400000}
            return {"status": "COMPLETED"}
        validate_command(args[2], args[3:])
        calls.append(list(map(str, args)))
        return dict(training_budget=400000, initialization="fresh", selection_policy={}, contract_hash="native-fixture",
                    transfer={"calibration_hash": "fixture", "coefficient_policy": {}})
    def run(name, module, *args, **kw):
        args = list(map(str, args))
        validate_command(module, args)
        calls.append(["python", "-m", module, *args])
        if "--stop-after-update" in args:
            step = int(args[args.index("--stop-after-update") + 1])
            write_json(Path(args[args.index("--output") + 1]) / "native-session.json",
                       {"status": "PILOT_PAUSED", "durable_updates": step}, overwrite=True)
        if args[0] == "probe":
            write_json(args[args.index("--output") + 1], {"contract_hash": "native-fixture",
                       "step": int(args[args.index("--update") + 1])})
    ns.update(execute_json=execute_json, run=run)
    exec(source["teacher-extraction"], ns)
    exec(source["teacher-projection"], ns)
    exec(source["transfer-training"], ns)
    training = [c for c in calls if c[2:4] == ["alignment_transfer_s2ut.benchmark", "train"]]
    repeats = 2 if mode == "pilot" else 1
    assert len(training) == 3 * repeats
    assert [c[c.index("--method") + 1] for c in training] == [
        method for method in ("distillation", "annealed_distillation", "mask_distillation") for _ in range(repeats)]
    assert all(c[c.index("--baseline") + 1] == str(ns["BASELINE"]) for c in training)
    assert all(c[c.index("--teacher") + 1] == str(ns["TEACHER_ROOT"]) for c in training)
    assert all("--max-update" not in c for c in training)
    assert all(("--stop-after-update" in c) == (mode == "pilot") for c in training)
    for command in training:
        method = command[command.index("--method") + 1]
        assert ("--kl-lambda" in command) == (method != "mask_distillation")
        assert ("--mask-lambda" in command) == (method == "mask_distillation")
        if method != "mask_distillation":
            assert command[command.index("--kl-lambda") + 1] == "1.0"
        else:
            assert command[command.index("--mask-lambda") + 1] == "10.0"
    exec(source["register-transfers"], ns)
    assert [name for name, _, _ in ns["conditions"]] == (
        ["baseline"] if mode == "pilot" else ["baseline", "distillation", "mask_distillation"])
    attention = next(c for c in calls if c[2] == "alignment_transfer_s2ut.extract_t2tt_attention")
    assert "--teacher-training-manifest" in attention and "--all-layers" in attention


def test_external_text_evaluation_skips_speech_restoration(tmp_path):
    source, ns = namespace(tmp_path, "evaluate")
    ns.update(EVALUATE_S2UT=False, EVALUATE_T2TT_EXTERNAL=True, REFERENCE_BENCHMARK="saved-reference")
    output = tmp_path / "external-text" / ns["T2TT_RUN_ID"] / ns["T2TT_TOKENIZER"] / "report/text-bleu.json"
    calls = []
    def execute_json(*args, **kw):
        validate_command(args[2], args[3:])
        calls.append(args[2])
        return {}
    def run(name, module, *args, **kw):
        validate_command(module, args)
        calls.append(module)
        if args[0] == "evaluate":
            write_json(output, {"text_bleu": 1.})
    ns.update(execute_json=execute_json, run=run)
    exec(source["external-text"], ns)
    for identity in ("restore-inputs", "registration", "restore-speech-artifacts", "restore-models", "evaluate"):
        exec(source[identity], ns)
    assert calls == ["alignment_transfer_s2ut.evaluate_t2tt_external"] * 3


def test_text_only_training_skips_speech_preparation(tmp_path):
    source, ns = namespace(tmp_path, "training")
    set_training_switches(source, ns, PREPARE_S2UT=False, RUN_T2TT=True)
    calls = []
    ns.update(execute=lambda *a, **kw: calls.append(kw.get("name")),
              execute_json=lambda *a, **kw: calls.append(kw.get("name")) or {})
    for cell in ("audio-staging", "speech-preparation", "text-paths", "text-input", "text-train", "text-restore"):
        exec(source[cell], ns)
    assert calls == ["prepare-external-text", "text-t2tt-training"]


def set_training_switches(source, ns, **switches):
    settings = source["settings"].replace("PREPARE_AUDIO_PACKS = True", "PREPARE_AUDIO_PACKS = False", 1)
    for key, enabled in switches.items():
        if enabled:
            settings = settings.replace(f"{key} = False #@param", f"{key} = True #@param", 1)
        else:
            settings = settings.replace(f"{key} = True #@param", f"{key} = False #@param", 1)
    exec(settings, ns)


@pytest.mark.parametrize("projection_audit", [False, True])
def test_saved_teacher_resume_skips_intermediates_and_cannot_build(tmp_path, projection_audit):
    source, ns = namespace(tmp_path, "training")
    switches = {"RUN_DISTILLATION": True}
    if projection_audit:
        switches |= {"RUN_TEACHER_PROJECTION_AUDIT": True, "CHECK_SAVED_BASELINE": True, "RUN_NATIVE_SMOKE_TEST": True}
    set_training_switches(source, ns, **switches)
    assert ns["NEED_TEACHER"] and not ns["NEED_TEXT"]
    assert ns["RESTORE_SPEECH_ONLY"]
    events = []
    ns.update(config={}, execute=lambda *a, **kw: events.append(kw["name"]),
              execute_json=lambda *a, **kw: events.append(kw["name"]),
              run=lambda name, *a, **kw: events.append((name, kw.get("restore_only", False))),
              corpus_common=lambda **kw: events.append(("common", kw["restore_only"])),
              corpus_prepare=lambda **kw: events.append(("prepare", kw["restore_only"])),
              corpus_baseline=lambda **kw: events.append(("baseline", kw["restore_only"])),
              corpus_stage_audio=lambda **kw: events.append(("index-wavs", kw["create"])))
    for cell in ("baseline-readiness", "preflight", "audio-staging", "speech-preparation", "baseline",
                 "speech-artifacts", "text-paths", "text-input", "text-train", "text-restore",
                 "teacher-paths", "teacher-extraction"):
        exec(source[cell], ns)
    with pytest.raises(ValueError, match="RUN_TEACHER_ARTIFACTS=True"):
        exec(source["teacher-projection"], ns)
    write_json(Path(ns["PERSISTENT"]) / "stages/teacher-all-layers/pack/snapshot.json",
               {"files": {"stage-complete.json": "sha"}})
    exec(source["teacher-projection"], ns)
    expected = ["corpus-environment", "corpus-paper-dependencies", ("common", True), ("index-wavs", False),
                ("prepare", True), "corpus-registration-preflight", ("baseline", True),
                ("full-manifest", True), ("import-units", True), ("teacher-all-layers", True)]
    if projection_audit:
        expected = ["baseline-completion-check", *expected[:2], "corpus-native-fp16-test", *expected[2:],
                    ("teacher-projection-audit-v2", False)]
    assert events == expected


@pytest.mark.parametrize("verify", [False, True])
def test_baseline_registration_always_runs_but_provenance_is_optional(tmp_path, verify):
    source, ns = namespace(tmp_path, "training")
    set_training_switches(source, ns, RUN_DISTILLATION=True, RUN_BASELINE_PROVENANCE_CHECK=verify)
    ns.update(BASELINE=tmp_path / "baseline.json", BACKBONE_CONFIG=tmp_path / "backbone.json")
    write_json(ns["BASELINE"], {"checkpoint_updates": 400000, "training_budget": 400000, "selection_policy": {},
                                "backbone": {}})
    events = []
    ns.update(run=lambda name, *a, **kw: events.append(name),
              execute_json=lambda *a, **kw: events.append(kw["name"]))
    exec(source["registration"], ns)
    assert events == (["register-baseline", "baseline-provenance"] if verify else ["register-baseline"])


@pytest.mark.parametrize("name", ["training", "evaluate"])
def test_primary_defaults_and_corpus_settings_are_independent_of_dataset_names(tmp_path, name, monkeypatch):
    source, ns = namespace(tmp_path, name)
    assert ns["EXPERIMENT_ID"] == "experiment-001"
    assert ns["T2TT_RUN_ID"] == "t2tt-001"
    assert not any(brand in "".join(source.values()).lower() for brand in ("kokoro", "jparacrawl"))
    for key in ("CORPUS_ROOT", "S2ST_INPUT_MAP"):
        monkeypatch.setenv(key, ns["os"].environ.get(key, ""))
    ns.update(CORPUS_ROOT_OVERRIDE=str(tmp_path / "other-corpus"),
              SOURCE_MANIFEST_OVERRIDE=str(tmp_path / "manifests/pairs.jsonl"),
              RELEASE_SUMMARY_OVERRIDE="", EVALUATION_SPLIT="dev", config={})
    ns.update(execute_json=lambda *a, **kw: {"expected_pairs": None}, execute=lambda *a, **kw: None)
    exec(source["input-settings"], ns)
    assert ns["CORPUS_ROOT"] == tmp_path / "other-corpus"
    assert ns["SOURCE_MANIFEST"] == tmp_path / "manifests/pairs.jsonl"
    assert ns["RELEASE_SUMMARY"] is None
    ns["COMMON"] = tmp_path / "common"
    write_json(ns["COMMON"] / "dataset-lock.json", {
        "total_pairs": 7, "splits": {"train": {"pairs": 5}, "dev": {"pairs": 2}}, "wav_bytes_estimate": 1024})
    exec(source["helpers"], ns)
    calls = []
    ns["corpus_stage"] = lambda *a, **kw: calls.append(a)
    ns["corpus_common"]()
    assert calls[0][2] == "corpus" and "--summary" not in calls[0]
