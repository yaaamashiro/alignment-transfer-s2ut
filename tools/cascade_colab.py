"""Notebook orchestration. All child commands use the notebook's process logger."""
import os
from pathlib import Path

ARCHIVED_TEST = "test-43ec0be4e510877df2e3"


def clean_env():
    return {k: v for k, v in os.environ.items() if k not in
            ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "S2ST_INPUT_MAP", "CORPUS_ROOT", "S2ST_MODEL_ROOT")}


def checkout(execute, name, url, revision):
    path = Path("/content") / name
    if not (path / ".git").exists():
        execute("git", "clone", "--no-checkout", url, path, name=name + "-clone")
    execute("git", "-C", path, "fetch", "origin", revision, name=name + "-fetch")
    execute("git", "-C", path, "checkout", "--detach", revision, name=name + "-checkout")
    for command, expected in [(["rev-parse", "HEAD"], revision), (["status", "--porcelain"], "")]:
        result = execute("git", "-C", path, *command, capture_json=True, name=name + "-verify")
        if result.stdout.strip() != expected:
            raise ValueError("unexpected revision or dirty checkout: " + name)
    return path


def setup(execute):
    benchmark = checkout(execute, "cascade-benchmark", "https://github.com/yaaamashiro/ja-en-direct-s2st-benchmark.git",
                         "b0c0580b48a77f0113618438c60eb1f23c420e71")
    corpus = checkout(execute, "cascade-kokoro-corpus", "https://github.com/yaaamashiro/ja-en-direct-s2st-corpus.git",
                      "fd1a93049f997a0ef0640752e05aaa5e277d0e2c")
    env = clean_env()
    interpreters = []
    for name, packages in [
        ("asr-mt", ["transformers==4.57.3", "accelerate==1.12.0", "soundfile==0.13.1",
                    "sentencepiece==0.2.0", "protobuf==4.25.3", "numpy==2.2.6"]),
        ("kokoro", ["-r", corpus / "requirements/kokoro-colab.txt"]),
    ]:
        root = Path("/content/cascade-" + name + "-venv")
        python = root / "bin/python"
        execute("uv", "venv", "--python", "3.12", "--seed", "--allow-existing", root, env=env, name=name + "-venv")
        install = ["uv", "pip", "install", "--python", python]
        execute(*install, "--index-url", "https://download.pytorch.org/whl/cu126",
                "torch==2.7.1", "torchaudio==2.7.1", env=env, name=name + "-torch")
        execute(*install, *packages, env=env, name=name + "-dependencies")
        execute(python, "-I", "-m", "pip", "check", env=env, name=name + "-check")
        interpreters.append(python)
    kokoro = interpreters[1]
    probe = execute(kokoro, "-I", "-c", "from pathlib import Path; import unidic; "
                    "p=Path(unidic.DICDIR)/'version'; print(int(p.is_file() and "
                    "p.read_text().strip()=='unidic-3.1.0+2021-08-31'))",
                    capture_json=True, name="kokoro-dictionary", env=env)
    if probe.stdout.strip() != "1":
        execute(kokoro, "-I", "-m", "unidic", "download", "3.1.0+2021-08-31", env=env, name="kokoro-unidic")
    return benchmark, corpus, *interpreters


def evaluate(execute, stage, *, python, root, persistent, scope, split, manifest, config, revision, s2ut,
             bleu, chrf, use_blaser, sonar, references, generate, selection):
    stages = Path(persistent) / "stages"
    legacy = stages / ("cascade-kokoro-" + scope)
    prefix = "final-cascade-" + scope
    folder = Path(root) / "final-cascade" / scope
    inputs = ["--manifest", manifest, "--split", split]
    options = ["--asr-config", config, "--revision", revision]
    if bleu:
        options.append("--bleu")
    if chrf:
        options.append("--chrf")
    if use_blaser:
        options.append("--include-blaser")
    if s2ut:
        options.extend(["--s2ut", s2ut])
    if scope == ARCHIVED_TEST and Path(persistent).name == "experiment-001":
        # This exact completed experiment has pinned receipts. Never silently regenerate it.
        options.extend(["--legacy", legacy])
    else:
        bench, corpus, asr_python, tts_python = setup(execute)
        upstream = []
        if split == "dev":
            # Resolve the stream map on this VM. Cached paths alone cannot restore local audio.
            execute(python, Path(__file__).with_name("cascade.py"), "sources", *inputs,
                    "--output", folder / "sources", name=prefix + "-sources")
            upstream = ["--sources", folder / "sources/sources.json"]
        for phase in ("asr", "mt", "tts"):
            tts = phase == "tts"
            extra = ["--config", corpus / "configs/production-kokoro-jparacrawl-l4-302k.yaml"] if tts else []
            stage(prefix + "-" + phase, "cascade.py", phase, *inputs, *upstream, *extra,
                  "--checkout", corpus if tts else bench, output=folder / phase,
                  python=tts_python if tts else asr_python, restore_only=not generate)
            upstream = ["--upstream", folder / phase / "predictions.jsonl"]
        options.extend(upstream)
        if bleu or chrf:
            stage(prefix + "-metrics-asr", "cascade.py", "metrics-asr", *inputs, *upstream,
                  "--asr-config", config, output=folder / "metrics-asr")
            options.extend(["--asr", folder / "metrics-asr/predictions.jsonl"])
        if use_blaser:
            stage(prefix + "-metrics-blaser", "cascade.py", "metrics-blaser", *inputs, *upstream,
                  "--references", references, python=sonar, output=folder / "metrics-blaser")
            options.extend(["--blaser", folder / "metrics-blaser/predictions.jsonl", "--references", references])
    output = folder / ("compare-" + selection)
    name = prefix + "-compare-" + selection
    stage(name, "cascade.py", "compare", *inputs, *options, output=output)
    print("Cascade comparison", output, stages / name)
    return output
