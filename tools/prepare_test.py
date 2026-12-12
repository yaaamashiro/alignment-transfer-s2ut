"""Verify the independent speech release and stage only held-out evaluation inputs."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

from alignment_transfer_s2ut.benchmark_data import derived_output
from alignment_transfer_s2ut.colab_runtime import runtime
from alignment_transfer_s2ut.data.manifest import corpus_audio_path, manifest_hash, text_manifest_hash, validate
from alignment_transfer_s2ut.io import ArtifactStore, digest, file_hash, read_json, read_jsonl, write_json, write_jsonl
from alignment_transfer_s2ut.progress import progress


def verified_release(root, release, training_lock):
    """Bind a native release in full, or verify the original Train/Dev prefix of an extension."""
    summary_file = release / "summary.json"
    if not summary_file.is_file() or not (release / "accepted.jsonl").is_file():
        raise ValueError(f"Missing independent Test release at {release}. No Dev fallback.")
    summary_bytes = summary_file.read_bytes()
    summary = json.loads(summary_bytes)
    lock = read_json(training_lock)
    if summary.get("complete") is not True or not summary.get("test", {}).get("accepted"):
        raise ValueError("Test requires a completed release with QC-accepted Test pairs. No Dev fallback.")
    # import_corpus hashes every accepted row but only exports Train and Dev.
    registered_test = lock["release_pairs"] - lock["total_pairs"]
    if (registered_test < 0 or lock["splits"]["test"]["pairs"] or
            lock["total_pairs"] != sum(lock["splits"][s]["pairs"] for s in ("train", "dev"))):
        raise ValueError("inconsistent training lock or Test rows in training data")
    original, combined, held_out = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    migration = summary.get("migration")
    split_hashes = {s: hashlib.sha256() for s in ("train", "dev", "test")}
    counts, rows, declared = Counter(), [], []
    ids, texts, audio = set(), set(), set()
    with (release / "accepted.jsonl").open("rb") as stream:
        for line in stream:
            combined.update(line)
            raw = json.loads(line)
            key, split = raw["pair_id"], raw["split"]
            if (split not in ("train", "dev", "test") or raw.get("qc_status") != "accepted"
                    or not isinstance(key, str) or not key.strip() or any(c in key for c in "\t\r\n/\\")
                    or key in ids):
                raise ValueError(f"invalid, rejected or duplicate release pair: {key}")
            ids.add(key)
            split_hashes[split].update(line)
            counts[split] += 1
            if len(ids) % 4096 == 0:
                progress("verify extended speech release", len(ids), summary["accepted_pairs"])
            if split != "test":
                if rows and (not registered_test or migration):
                    raise ValueError("Test must follow the unchanged Train/Dev prefix")
                original.update(line)
                texts.add(digest([raw["ja_text"], raw["en_text"]]))
                audio.add((raw["ja_sha256"], raw["en_sha256"]))
                continue
            held_out.update(line)
            if migration:
                declared.append(dict(raw, ja_audio=raw["ja_wav_16k"], en_audio=raw["en_wav_16k"]))
            row = dict(pair_id=key, split=split)
            for lang in ("ja", "en"):
                name = lang + "_audio"
                path = raw.get(name + "_corpus_relative") or raw.get(name) or raw.get(lang + "_wav_16k")
                if migration:
                    path = raw[lang + "_wav_16k"]
                row[name], row[name + "_corpus_relative"] = corpus_audio_path(
                    path, root / "test-only" if migration else root, lang)
                for suffix in ("_sha256", "_text", "_duration"):
                    row[lang + suffix] = raw[lang + suffix]
            rows.append(row)
    if (len(ids) != summary["accepted_pairs"] or any(counts[s] != summary[s]["accepted"]
            for s in ("train", "dev", "test")) or not rows):
        raise ValueError("accepted split counts differ from the release summary")
    if any(counts[s] != lock["splits"][s]["pairs"] for s in ("train", "dev")):
        raise ValueError("Train/Dev counts differ from registration")
    if registered_test:
        if counts["test"] != registered_test or combined.hexdigest() != lock["source_manifest_sha256"]:
            raise ValueError("Train/Dev/Test release differs from the registered manifest")
    elif original.hexdigest() != lock["source_manifest_sha256"]:
        raise ValueError("extended release does not preserve the original Train/Dev manifest and order")
    hashes = {s + ".jsonl": h.hexdigest() for s, h in split_hashes.items()}
    hashes["accepted.jsonl"] = combined.hexdigest()
    if migration or "release_sha256" in summary:
        if any(summary.get("release_sha256", {}).get(k) != v for k, v in hashes.items()):
            raise ValueError("Test release SHA-256 mismatch")
    if "migration" in summary:
        if not migration or migration.get("train_dev_byte_identical") is not True or (
                migration.get("cross_split_overlap") != 0 or
                migration["legacy_sha256"]["accepted.jsonl"] != original.hexdigest() or
                migration["test_sha256"]["accepted.jsonl"] != held_out.hexdigest() or
                migration["test_sha256"]["test.jsonl"] != held_out.hexdigest() or
                any(migration["legacy_sha256"][s + ".jsonl"] != hashes[s + ".jsonl"] or
                    migration["legacy_split_hashes"][s] != migration["new_split_hashes"][s]
                    for s in ("train", "dev")) or
                migration["new_split_hashes"]["test"] != dict(
                    speech_manifest_hash=manifest_hash(declared), text_manifest_hash=text_manifest_hash(declared))):
            raise ValueError("Test migration provenance mismatch")
    for row in validate(rows, check_audio=False):
        if (digest([row["ja_text"], row["en_text"]]) in texts or
                (row["ja_sha256"], row["en_sha256"]) in audio):
            raise ValueError("Test pair overlaps Train/Dev: " + row["pair_id"])
    identity = dict(release=str(release), corpus_root=str(root), accepted_sha256=combined.hexdigest(),
                    summary_sha256=hashlib.sha256(summary_bytes).hexdigest(), test_sha256=held_out.hexdigest(),
                    training_source_sha256=lock["source_manifest_sha256"], training_lock_sha256=file_hash(training_lock),
                    counts=dict(counts), release_hashes=hashes, migration=migration)
    if registered_test:
        identity["train_dev_sha256"] = original.hexdigest()
    return rows, identity


def stage_test(root, release, training_lock, local, packs):
    runtime()
    from direct_s2st.drive_staging import stage_audio

    rows, identity = verified_release(root, release, training_lock)
    scope = "test-" + digest(identity)[:20]
    local = derived_output(local, root, release) / scope
    packs = derived_output(packs, root, release)
    common = local / "common"
    write_jsonl(common / "test.jsonl", rows, overwrite=True)
    with patch.dict(os.environ, CORPUS_ROOT=str(root / "test-only" if identity["migration"] else root)):
        mapped = stage_audio(common, packs, local / "audio", splits=("test",), languages=("ja", "en"))
    for row in rows:
        for lang in ("ja", "en"):
            key = lang + "_audio"
            row[key] = mapped[row[key]]["local"]
            del row[key + "_corpus_relative"]
            if file_hash(row[key]) != row[lang + "_sha256"]:
                raise ValueError("staged Test WAV differs from release: " + row["pair_id"])
    identity["manifest_hash"] = manifest_hash(rows)
    write_jsonl(local / "test.jsonl", rows, overwrite=True)
    write_json(local / "release.json", identity, overwrite=True)
    return dict(scope=scope, directory=str(local), **identity)


def prepare_test_units(manifest, data_lock, output, cache):
    """Reuse the pinned extractor and UER's reduced-unit artifact reader. No vocabulary fitting."""
    bench = runtime()
    from direct_s2st.artifacts import download_artifact
    from direct_s2st.config import load_config
    from direct_s2st.s2ut.extract_units import extract_units, extractor_from_config
    from direct_s2st.s2ut.unit_storage import sequence

    rows = read_jsonl(manifest)
    if manifest.name != "test.jsonl" or not rows or any(r["split"] != "test" for r in rows):
        raise ValueError("unit extraction requires a nonempty Test-only manifest")
    config = load_config(Path(bench.__file__).resolve().parents[2] / "configs/s2ut/prepare.yaml")
    km, hubert = config["kmeans"], config["hubert"]
    settings = dict(hubert_model=hubert["model"], hubert_revision=hubert["revision"],
                    hubert_layer=config["hubert_layer"], kmeans_clusters=config["kmeans_clusters"],
                    kmeans_sha256=km["sha256"], kmeans_artifact=km["artifact"])
    lock = read_json(data_lock)
    if lock["target"] != "reduced_units" or any(lock["unit_configuration"][k] != v for k, v in settings.items()):
        raise ValueError("Test HuBERT/KM configuration differs from training")
    download_artifact(km["source_url"], cache / km["path"], sha256=km["sha256"])
    result = extract_units(manifest.parent, output, extractor=extractor_from_config(config, cache),
                           split="test", clusters=settings.pop("kmeans_clusters"), resume=True, **settings)
    store = ArtifactStore(output)
    for row, record in zip(rows, read_jsonl(result["manifest"]), strict=True):
        key = row["pair_id"]
        if record["pair_id"] != key or record["split"] != "test":
            raise ValueError("Test unit IDs differ from release")
        reduced = sequence(record, "reduced", config["kmeans_clusters"])
        store.put(key, dict(split="test", en_audio_hash=row["en_sha256"], stage="units",
                            unit_config_hash=digest(lock["unit_configuration"])),
                  dict(reduced_units=reduced), overwrite=True)
    return dict(samples=len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    stage = sub.add_parser("stage")
    for name in ("root", "release", "training-lock", "local", "packs"):
        stage.add_argument("--" + name, required=True, type=Path)
    units = sub.add_parser("units")
    for name in ("manifest", "data-lock", "output", "cache"):
        units.add_argument("--" + name, required=True, type=Path)
    args = vars(parser.parse_args())
    os.environ.pop("S2ST_INPUT_MAP", None)
    os.environ.pop("CORPUS_ROOT", None)
    result = (stage_test if args.pop("action") == "stage" else prepare_test_units)(**args)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
