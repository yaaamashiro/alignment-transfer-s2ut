"""Independent Japanese ASR -> English MT -> Kokoro stages and final speech metrics."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import fmean
import sys

# Standalone inference interpreters run with -I. Never install alignment into them.
if __name__ == "__main__":
    if sys.flags.isolated:
        for name in ("PYTHONPATH", "S2ST_INPUT_MAP", "CORPUS_ROOT", "S2ST_MODEL_ROOT"):
            os.environ.pop(name, None)
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "src")]

from alignment_transfer_s2ut.data.manifest import manifest_hash, validate
from alignment_transfer_s2ut.io import ArtifactStore, digest, file_hash, local_path, read_json, read_jsonl, write_json, write_jsonl
from alignment_transfer_s2ut.progress import progress
from final_evaluation import METRICS, asr_scores, evaluation_rows, read_json_asr, write_csv

POLICY = dict(
    benchmark="b0c0580b48a77f0113618438c60eb1f23c420e71",
    corpus="fd1a93049f997a0ef0640752e05aaa5e277d0e2c",
    asr=dict(model_id="openai/whisper-large-v3-turbo", revision="60be3615a4d667e1258e8ad29130467587c489aa"),
    mt=dict(model_id="facebook/nllb-200-distilled-600M", revision="f8d333a098d19b4fd9a8b18f94170487ad3f821d",
            source_language="jpn_Jpan", target_language="eng_Latn"),
    tts=dict(model_id="hexgrad/Kokoro-82M", revision="f3ff3571791e39611d31c381e3a41a3af07b4987",
             package_version="0.9.4", en_voice="af_heart", speed=1.0, native_sample_rate=24000),
    waveform="FP32 / SoXR HQ / 16000 Hz mono PCM_16")
SYSTEM = "cascade-kokoro"


def load_model(args):
    if args.phase in ("asr", "mt", "tts"):
        sys.path.insert(0, str(args.checkout / "src"))
    if args.phase == "asr":
        from direct_s2st.cascade.asr import WhisperASR
        return WhisperASR(**POLICY["asr"])
    if args.phase == "mt":
        from direct_s2st.cascade.mt import NllbTranslator
        return NllbTranslator(**POLICY["mt"])
    if args.phase == "tts":
        from s2st_corpus.config import load_config
        from s2st_corpus.kokoro_backend import KokoroBackend
        from s2st_corpus.audio import resample_mono, atomic_write_wav
        cfg = load_config(args.config).tts
        if any(getattr(cfg, k) != v for k, v in POLICY["tts"].items()):
            raise ValueError("unexpected Kokoro configuration")
        backend = KokoroBackend(cfg)
        backend.model.float().eval()

        def synthesize(text, path):
            audio, rate = backend.generate(text, "en")
            atomic_write_wav(path, resample_mono(audio, rate, 16000), 16000, "PCM_16")
        return synthesize
    if args.phase == "metrics-asr":
        from transformers import pipeline
        from alignment_transfer_s2ut.data.audio import waveform
        cfg = read_json_asr(args.asr_config)
        asr = pipeline("automatic-speech-recognition", model=cfg["model"], revision=cfg["revision"], device="cuda")

        def recognize(path):
            wave, rate = waveform(path)
            return asr({"array": wave.numpy(), "sampling_rate": rate},
                       generate_kwargs=cfg.get("generate_kwargs", {}))["text"]
        return recognize
    raise ValueError(args.phase)


def blaser(args, rows):
    import torch
    import final_blaser as fb
    device = torch.device("cuda")
    shared = read_json(args.references)
    policy = fb.runtime_policy(device)
    if (shared["manifest_hash"] != manifest_hash(rows) or shared["ids"] != [r["pair_id"] for r in rows]
            or any(shared["policy"][k] != v for k, v in policy.items())):
        raise ValueError("different SONAR references or runtime")
    store = ArtifactStore(args.references.parent / "embeddings")
    card, en = fb.model_card("en")
    if en != shared["policy"]["en"]:
        raise ValueError("SONAR encoder changed")
    ref, weights = fb.model_card("ref")
    from sonar.models.blaser import get_blaser_model_hub
    encoder = fb.speech_encoder(card, device)
    model = get_blaser_model_hub().load(ref, device=device, dtype=torch.float32).eval()

    def score(row, prediction):
        vectors = []
        for lang in ("ja", "en"):
            _, packet = store.get(lang + ":" + row["pair_id"], dict(audio_hash=row[lang + "_sha256"],
                                  model=shared["policy"][lang], audio_policy=policy))
            vectors.append(torch.from_numpy(packet["embedding"]).unsqueeze(0).to(device))
        with torch.inference_mode():
            mt = fb.encode(encoder, [(prediction["en_audio"], prediction["generated_audio_hash"])])
            return model(src=vectors[0], ref=vectors[1], mt=mt).item()
    return score, dict(shared["policy"], blaser=weights, mode="speech/speech/speech", aggregation="arithmetic mean")


def ordered(rows, ids):
    if [r["pair_id"] for r in rows] != ids or len(set(ids)) != len(ids):
        raise ValueError("Cascade pair IDs or order differ")
    return rows


def stage(args, rows):
    phase, out = args.phase, args.output
    ids = [r["pair_id"] for r in rows]
    sources = read_json(args.sources) if args.sources else {}
    if phase == "metrics-asr":
        from alignment_transfer_s2ut.preprocessing import pinned_model
        pinned_model(read_json_asr(args.asr_config))
    previous = ordered(read_jsonl(args.upstream), ids) if args.upstream else [{"pair_id": k} for k in ids]
    identity = dict(system=SYSTEM, phase=phase, policy=POLICY, manifest_hash=manifest_hash(rows),
                    implementation=file_hash(__file__), split=args.split,
                    upstream=file_hash(args.upstream) if args.upstream else None,
                    asr_config_hash=file_hash(args.asr_config) if args.asr_config else None,
                    references_hash=file_hash(args.references) if args.references else None)
    if args.upstream:
        parent = read_json(args.upstream.parent / "identity.json")
        expected = {"mt": "asr", "tts": "mt"}.get(phase, "tts")
        if (parent["phase"] != expected or parent["output_hash"] != identity["upstream"] or
                any(parent[k] != identity[k] for k in ("system", "implementation", "manifest_hash", "split", "policy"))):
            raise ValueError("Cascade upstream identity mismatch")
    tag = digest(identity)
    results, model, policy = [], None, None
    for i, (row, pred) in enumerate(zip(rows, previous, strict=True), 1):
        key = row["pair_id"]
        cache = out / "cache" / (digest(key) + ".json")
        if phase == "asr":
            path = Path(sources[key]) if sources else local_path(row["ja_audio"])
            if file_hash(path) != row["ja_sha256"]:
                raise ValueError("source waveform hash mismatch: " + key)
        if phase.startswith("metrics-") and not pred.get("error"):
            if file_hash(pred["en_audio"]) != pred["generated_audio_hash"]:
                raise ValueError("generated waveform hash mismatch: " + key)
        if cache.exists():
            saved = read_json(cache)
            result = saved["row"]
            if saved["identity"] != tag or result["pair_id"] != key:
                raise ValueError("Cascade cache mismatch: " + key)
            policy = saved.get("blaser_policy") or policy
        else:
            result = dict(pred)
            if not pred.get("error"):
                if model is None:
                    if phase == "metrics-blaser":
                        model, policy = blaser(args, rows)
                    else:
                        model = load_model(args)
                if phase in ("asr", "mt"):
                    field = "asr_ja_text" if phase == "asr" else "mt_en_text"
                    result[field] = model(path if phase == "asr" else pred["asr_ja_text"]).strip()
                    if not result[field]:
                        result["error"] = "empty_" + phase
                elif phase == "tts":
                    audio = out / "audio" / (digest(key) + ".wav")
                    try:
                        model(pred["mt_en_text"], audio)
                    except (ValueError, RuntimeError) as exc:
                        if "cuda" in str(exc).lower() or "out of memory" in str(exc).lower():
                            raise
                        result["error"] = f"tts: {exc}"
                    else:
                        result.update(en_audio=str(audio), generated_audio_hash=file_hash(audio))
                elif phase == "metrics-asr":
                    result["hypothesis"] = model(pred["en_audio"])
                else:
                    result["score"] = model(row, pred)
            if phase == "metrics-asr":
                result.setdefault("hypothesis", "")
                if not result["hypothesis"].strip() and not result.get("error"):
                    result["empty_evaluation_asr"] = True
            write_json(cache, dict(identity=tag, row=result, blaser_policy=policy))
        if phase == "tts" and not result.get("error") and file_hash(result["en_audio"]) != result["generated_audio_hash"]:
            raise ValueError("cached TTS audio differs: " + key)
        results.append(result)
        progress("cascade " + phase, i, len(rows), detail=result.get("error"))
    dest = out / "predictions.jsonl"
    write_jsonl(dest, results, overwrite=True)
    write_json(out / "identity.json", dict(identity, output_hash=file_hash(dest), blaser_policy=policy), overwrite=True)


# Exact Drive receipt digests for the reviewed one-off pipeline. Never execute its commands.
LEGACY = {
    "metrics-compare": [
        "07d797e6a0c31a254203a9e7411022c077df958e5a36027c4bc8f3b2400f341e"
    ],
    "metrics-blaser": [
        "ba1b8f4223393ca7e30293ca5737c28537ff28f355bf44241c3de7daeaae7c23"
    ],
    "metrics-asr": [
        "11189e9c9029232228c4b4d265ab4552c4624d796a658015e87af34d450882ba",
        "458137e0df0bff9c75e1a89e2091a048ee007572c02296ae4c99241558912e0b"
    ],
    "tts": [
        "e9680f40113d1e9d8e14ec29c45d04c3f8045b7a8b75251b88c05579c57a9142"
    ],
    "mt": [
        "80fd573be4da8d56b30762a11be88d907affd7a89b4589730cf4a3d3cc9404c7",
        "bdb0578ef079e97b064d19cdb31c89a010f5fff501b8c08e3270339b6d3dc23c"
    ],
    "asr": [
        "09870b856ede23f44e8d26fa77d88a8f8052e526d8ba11aaad35a2266bf9aec1",
        "1d93e62be14d982f600e894af4e08e2db1ca39bcbfd445ae24443d32d1d5f19e"
    ]
}


def import_saved(args, rows):
    import hashlib
    import zipfile
    from tempfile import TemporaryDirectory
    import shutil

    ids = [r["pair_id"] for r in rows]
    members = {}
    hashes = {}
    for phase in ("asr", "mt", "tts", "metrics-asr", "metrics-blaser", "metrics-compare"):
        folder = args.legacy.parent / (args.legacy.name + "-" + phase)
        markers = sorted(folder.glob("*/snapshot.json"))
        if [file_hash(p) for p in markers] != LEGACY[phase]:
            raise ValueError("unrecognized legacy Cascade receipts: " + phase)
        state = read_json(markers[-1])
        identity = state["identity"]
        inputs = identity["inputs"]
        if file_hash(args.manifest) != inputs[identity["command"][identity["command"].index("--manifest") + 1]]:
            raise ValueError("legacy Cascade manifest changed")
        upstream = {"mt": "asr", "tts": "mt"}.get(phase, "tts")
        if phase != "asr" and hashes[upstream] not in inputs.values():
            raise ValueError("legacy upstream mismatch")
        name = {"metrics-asr": "asr.json", "metrics-blaser": "blaser.json",
                "metrics-compare": "comparison.csv"}.get(phase, "predictions.jsonl")
        if "stage-complete.json" not in state["files"]:
            raise ValueError("incomplete legacy stage")
        # Final ZIP contains the consolidated output even for incremental stages.
        with TemporaryDirectory(dir=args.output.parent) as temp:
            path = Path(temp) / "snapshot.zip"
            shutil.copyfile(markers[-1].with_name("snapshot.zip"), path)
            if file_hash(path) != state["zip_sha256"]:
                raise ValueError("legacy ZIP hash mismatch")
            with zipfile.ZipFile(path) as archive:
                data = archive.read(name)
                if phase == "tts":
                    for key in ids:
                        wav = "audio/" + key + ".wav"
                        if hashlib.sha256(archive.read(wav)).hexdigest() != state["files"][wav]:
                            raise ValueError("legacy waveform differs: " + key)
        hashes[phase] = hashlib.sha256(data).hexdigest()
        if hashes[phase] != state["files"][name]:
            raise ValueError("legacy member hash mismatch")
        if name == "predictions.jsonl":
            members[phase] = ordered([json.loads(line) for line in data.splitlines()], ids)
        elif name.endswith(".json"):
            members[phase] = json.loads(data)
        else:
            import csv
            members[phase] = next(csv.DictReader(data.decode().splitlines()))
        progress("verified legacy Cascade " + phase)
    asr, bl = members["metrics-asr"], members["metrics-blaser"]
    identity = asr["identity"]
    if (identity != bl["identity"] or identity["manifest_hash"] != manifest_hash(rows)
            or identity["predictions_hash"] != hashes["tts"] or identity["system"] != SYSTEM
            or identity["asr_config_hash"] != file_hash(args.asr_config)
            or set(asr["asr_hypotheses"]) != set(ids) or asr["failed_ids"] or bl["failed_ids"]):
        raise ValueError("legacy evaluation identity mismatch")
    ordered(bl["rows"], ids)
    for i, key in enumerate(ids):
        pred = members["mt"][i]
        if pred["asr_ja_text"] != members["asr"][i]["asr_ja_text"]:
            raise ValueError("legacy ASR/MT disagree")
        pred.update(hypothesis=asr["asr_hypotheses"][key], score=bl["rows"][i]["score"],
                    archived_audio="audio/" + key + ".wav")
    return members["mt"], bl["policy"], members["metrics-compare"]


def collect(args, rows):
    ids = [r["pair_id"] for r in rows]
    predictions = ordered(read_jsonl(args.upstream), ids)
    policy = None
    for phase, path in (("tts", args.upstream), ("metrics-asr", args.asr), ("metrics-blaser", args.blaser)):
        if not path:
            continue
        state = read_json(path.parent / "identity.json")
        if (state["phase"] != phase or state["policy"] != POLICY or state["implementation"] != file_hash(__file__)
                or state["output_hash"] != file_hash(path) or state["manifest_hash"] != manifest_hash(rows)
                or phase != "tts" and state["upstream"] != file_hash(args.upstream)
                or phase == "metrics-asr" and state["asr_config_hash"] != file_hash(args.asr_config)
                or phase == "metrics-blaser" and state["references_hash"] != file_hash(args.references)):
            raise ValueError("different Cascade evaluation inputs")
        if phase == "tts":
            continue
        field = "hypothesis" if phase == "metrics-asr" else "score"
        policy = state["blaser_policy"] or policy
        for pred, item in zip(predictions, ordered(read_jsonl(path), ids), strict=True):
            if not pred.get("error"):
                pred[field] = item[field]
    return predictions, policy, None


def compare(args, rows):
    ids = [r["pair_id"] for r in rows]
    pred, policy, previous = (import_saved if args.legacy else collect)(args, rows)
    good = [p for p in pred if not p.get("error")]
    metrics = dict.fromkeys(METRICS)
    if args.bleu or args.chrf:
        hypotheses = {p["pair_id"]: "" if p.get("error") else p["hypothesis"] for p in pred}
        scores = asr_scores(ids, {r["pair_id"]: r["en_text"] for r in rows}, hypotheses, chrf=args.chrf)
        for key, value in scores.items():
            if key != "asr_bleu" or args.bleu:
                metrics[key] = dict(value, successes=len(good), failures=len(ids)-len(good))
    if args.blaser or args.legacy and args.include_blaser:
        if any(not math.isfinite(p["score"]) for p in good):
            raise ValueError("non-finite BLASER score")
        mean = fmean(p["score"] for p in good) if good else None
        metrics["blaser"] = dict(score=mean if len(good) == len(ids) else None,
                                 successful_only_score=mean, successes=len(good), samples=len(ids),
                                 failures=len(ids)-len(good), policy=policy)
    if previous:
        for key, metric in metrics.items():
            if metric and not math.isclose(metric["score"], float(previous[key]), abs_tol=1e-9):
                raise ValueError("legacy score mismatch: " + key)
    config = read_json_asr(args.asr_config) if args.bleu or args.chrf else None
    report = dict(split=args.split, samples=len(ids), sample_ids=ids, manifest_hash=manifest_hash(rows),
                  models=[], paired_bootstrap=[], asr_model=config)
    if args.s2ut:
        other = read_json(args.s2ut)
        for key in ("split", "samples", "sample_ids", "manifest_hash", "asr_model"):
            if report[key] != other[key]:
                raise ValueError("different S2UT comparison inputs: " + key)
        for model in other["models"]:
            for key in ("asr_bleu", "asr_chrf", "blaser"):
                left, right = metrics[key], model["metrics"][key]
                if bool(left) != bool(right) or left and any(left.get(k) != right.get(k)
                        for k in ("policy", "signature", "samples", "sacrebleu")):
                    raise ValueError("different scoring settings: " + key)
        report = other
    report["models"].insert(0, dict(method=SYSTEM, inference=POLICY, metrics=metrics,
        failures=len(ids)-len(good), implementation=file_hash(__file__),
        predictions_sha256=file_hash(args.upstream) if args.upstream else None,
        legacy_receipts=LEGACY if previous else None, revision=args.revision))
    write_jsonl(args.output / (args.split + "-cascade-pairs.jsonl"),
                [dict(p, source=r["ja_text"], reference=r["en_text"]) for r,p in zip(rows,pred,strict=True)], overwrite=True)
    write_csv(args.output / "comparison.csv", [dict(method=m["method"], **{
        k: v["score"] if v else None for k,v in m["metrics"].items()}) for m in report["models"]], ("method", *METRICS))
    write_json(args.output / "comparison.json", report, overwrite=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("asr", "mt", "tts", "metrics-asr", "metrics-blaser", "compare", "sources"))
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    for key in ("manifest", "output", "checkout", "config", "upstream", "references", "asr-config",
                "asr", "blaser", "legacy", "s2ut", "sources"):
        parser.add_argument("--" + key, type=Path, required=key in ("manifest", "output"))
    parser.add_argument("--revision")
    for key in ("bleu", "chrf", "include-blaser"):
        parser.add_argument("--" + key, action="store_true")
    args = parser.parse_args()
    if sys.flags.isolated and args.split == "dev":
        # The canonical Dev manifest already has absolute logical paths. Resolving
        # them without the stream map would stat every original Drive WAV.
        rows = validate([r for r in read_jsonl(args.manifest) if r["split"] == "dev"], check_audio=False)
    else:
        rows = evaluation_rows(args.manifest, args.split)
    if args.phase == "compare":
        compare(args, rows)
    elif args.phase == "sources":
        write_json(args.output / "sources.json", {r["pair_id"]: str(local_path(r["ja_audio"])) for r in rows}, overwrite=True)
    else:
        stage(args, rows)


if __name__ == "__main__":
    main()
