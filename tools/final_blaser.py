"""Reference-based BLASER 2.0 from verified Japanese/English speech."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
from statistics import fmean

from alignment_transfer_s2ut.data.manifest import manifest_hash
from alignment_transfer_s2ut.io import ArtifactStore, digest, file_hash, local_path, read_json, read_jsonl, write_json
from alignment_transfer_s2ut.progress import progress
from final_evaluation import evaluation_rows, exact_ids

SONAR_REVISION = "9c2812289f6a9ba9492e431f6160c7f59224b5c1"
ENCODER_REVISION = "a551c586dcf4a49c8fd847de369412d556a7f2f2"
REF_REVISION = "0e63d1c3d168ad9bbbe8109e3586d2908975bdc9"
ENCODER_ROOT = f"https://huggingface.co/facebook/SONAR/resolve/{ENCODER_REVISION}/fairseq2_native"
ASSETS = {
    "ja": ("sonar_speech_encoder_jpn", f"{ENCODER_ROOT}/sonar_speech_encoder_jpn.pt", ENCODER_REVISION,
           "c06041b8a745d14a1a9716668e7e1c97363f2cda5651ccbf88b80eebaafdd63b"),
    "en": ("sonar_speech_encoder_eng", f"{ENCODER_ROOT}/sonar_speech_encoder_eng.pt", ENCODER_REVISION,
           "d3b2e96463fa3bce0bf4e957f9aac0c882e1b4dd7a6d2f8c8b9cc1f157af3e66"),
    "ref": ("blaser_2_0_ref", f"https://huggingface.co/facebook/blaser-2.0-ref/resolve/{REF_REVISION}/model.pt", REF_REVISION,
            "10a756c75eb6913ede8e9f5a3e8180b98528fc4bf63ab9a50a9550a52d95b68a"),
}
SAMPLE_RATE = 16000


def model_card(key):
    import fairseq2
    import sonar  # Registers official models and assets.
    from fairseq2.context import get_runtime_context

    fairseq2.setup_fairseq2()
    context = get_runtime_context()
    name, url, revision, expected_sha = ASSETS[key]
    card = context.asset_store.retrieve_card(name)
    weights = context.asset_download_manager.download_checkpoint(url, name)
    sha = file_hash(weights)
    if sha != expected_sha:
        raise ValueError(f"official {name} checkpoint hash differs")
    card.field("checkpoint").set(weights.resolve().as_uri())
    return card, dict(model=name, url=url, revision=revision, sha256=sha)


def waveform_16k(path):
    import soundfile as sf
    import torch
    from torchaudio.functional import resample

    wave, rate = sf.read(local_path(path), dtype="float32", always_2d=True)
    mono = torch.from_numpy(wave.mean(axis=1)).unsqueeze(0)
    if not mono.numel() or not torch.isfinite(mono).all():
        raise ValueError(f"invalid BLASER waveform: {path}")
    return resample(mono, rate, SAMPLE_RATE) if rate != SAMPLE_RATE else mono


def speech_encoder(card, device):
    import torch
    from sonar.inference_pipelines.speech import SpeechToEmbeddingModelPipeline, get_sonar_speech_encoder_hub

    model = get_sonar_speech_encoder_hub().load(card, device=device, dtype=torch.float32)
    return SpeechToEmbeddingModelPipeline(encoder=model, device=device)


def encode(encoder, inputs):
    import torch
    if any(not sha or file_hash(path) != sha for path, sha in inputs):
        raise ValueError("BLASER waveform differs from its verified SHA-256")
    embeddings = encoder.predict([waveform_16k(path) for path, _ in inputs], batch_size=4)
    if embeddings.shape != (len(inputs), 1024) or not torch.isfinite(embeddings).all():
        raise ValueError("SONAR did not return finite 1024-dimensional speech embeddings")
    return embeddings


def runtime_policy(device):
    import torch
    return dict(sonar_revision=SONAR_REVISION, sonar=version("sonar-space"), fairseq2=version("fairseq2"),
                torch=torch.__version__, torchaudio=version("torchaudio"), soundfile=version("soundfile"),
                sample_rate=SAMPLE_RATE, audio="mono mean; torchaudio default resampling; float32",
                device=device.type)


def references(rows, output, device):
    import torch
    audio_policy = runtime_policy(device)
    policy = audio_policy.copy()
    store = ArtifactStore(output / "embeddings")
    for language in ("ja", "en"):
        card, identity = model_card(language)
        policy[language] = identity
        encoder = None
        for start in range(0, len(rows), 4):
            missing = []
            for row in rows[start:start + 4]:
                key = language + ":" + row["pair_id"]
                provenance = dict(audio_hash=row[f"{language}_sha256"], model=identity, audio_policy=audio_policy)
                if store.path(key).is_file():
                    store.verify_for_resume(key, provenance)
                else:
                    missing.append((key, provenance, row[f"{language}_audio"]))
            if missing:
                if encoder is None:
                    encoder = speech_encoder(card, device)
                vectors = encode(encoder, [(p, m["audio_hash"]) for _, m, p in missing]).float().cpu().numpy()
                for (key, metadata, _), vector in zip(missing, vectors, strict=True):
                    store.put(key, metadata, {"embedding": vector})
            progress("BLASER reference embeddings " + language, min(start + 4, len(rows)), len(rows))
        del encoder
        if device.type == "cuda":
            torch.cuda.empty_cache()
    result = dict(manifest_hash=manifest_hash(rows), ids=[row["pair_id"] for row in rows], policy=policy)
    write_json(output / "references.json", result, overwrite=True)
    return result


def score(rows, args, output, device):
    import torch
    from sonar.models.blaser import get_blaser_model_hub

    ids = [row["pair_id"] for row in rows]
    predictions = exact_ids(read_jsonl(args.predictions), ids)
    references_path = Path(args.references)
    shared = read_json(references_path)
    path = Path(args.record)
    checkpoint = read_json(path)["checkpoint_hash"]
    if (shared["manifest_hash"] != manifest_hash(rows) or shared["ids"] != ids
            or any(p.get("checkpoint_hash") != checkpoint or p.get("inference_beta") != 0 for p in predictions.values())):
        raise ValueError("BLASER reference IDs, manifest or prediction checkpoint differ")
    policy = runtime_policy(device)
    if any(shared["policy"].get(key) != value for key, value in policy.items()):
        raise ValueError("SONAR reference embedding runtime differs")
    card, english = model_card("en")
    if shared["policy"]["en"] != english:
        raise ValueError("SONAR English encoder differs from the shared reference encoder")
    blaser_card, blaser_weights = model_card("ref")
    identity = dict(checkpoint_hash=checkpoint, predictions_hash=file_hash(args.predictions),
                    manifest_hash=shared["manifest_hash"], ref_hash=file_hash(references_path),
                    policy={**shared["policy"], "blaser": blaser_weights,
                            "mode": "speech/speech/speech", "aggregation": "arithmetic mean"})
    store = ArtifactStore(references_path.parent / "embeddings")
    encoder = model = None
    scores = []
    for start in range(0, len(rows), 4):
        batch = rows[start:start + 4]
        missing = []
        batch_scores = {}
        for row in batch:
            key = row["pair_id"]
            cache = output / "scores" / (digest(key) + ".json")
            if cache.is_file():
                saved = read_json(cache)
                if saved["identity"] != digest(identity) or saved["pair_id"] != key:
                    raise ValueError("cached BLASER score input differs")
                batch_scores[key] = saved
            else:
                missing.append((row, cache))
        if missing:
            if encoder is None:
                encoder = speech_encoder(card, device)
                model = get_blaser_model_hub().load(blaser_card, device=device, dtype=torch.float32).eval()
            source, reference, audio = [], [], []
            for row, _ in missing:
                key = row["pair_id"]
                for lang, vectors in (("ja", source), ("en", reference)):
                    _, artifact = store.get(lang + ":" + key,
                                            dict(audio_hash=row[f"{lang}_sha256"], model=shared["policy"][lang],
                                                 audio_policy=policy))
                    vectors.append(torch.from_numpy(artifact["embedding"]))
                p = predictions[key]
                audio.append((p["en_audio"], p["generated_audio_hash"]))
            with torch.inference_mode():
                values = model(src=torch.stack(source).to(device), ref=torch.stack(reference).to(device),
                               mt=encode(encoder, audio)).flatten().tolist()
            for (row, cache), value in zip(missing, values, strict=True):
                key = row["pair_id"]
                batch_scores[key] = dict(identity=digest(identity), pair_id=key, score=value)
                write_json(cache, batch_scores[key])
        scores.extend({"pair_id": row["pair_id"], "score": batch_scores[row["pair_id"]]["score"]} for row in batch)
        progress("reference-based BLASER 2.0", len(scores), len(rows))
    result = dict(identity=identity, score=fmean(row["score"] for row in scores), rows=scores)
    write_json(output / (rows[0]["split"] + "-blaser.json"), result, overwrite=True)
    return dict(samples=len(scores), score=result["score"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--references")
    parser.add_argument("--record")
    parser.add_argument("--predictions")
    args = parser.parse_args()
    if bool(args.references) != bool(args.record) or bool(args.references) != bool(args.predictions):
        parser.error("supply --references, --record and --predictions together for reference-based scoring")
    import torch
    device = torch.device(args.device)
    rows = evaluation_rows(args.manifest, args.split)
    result = (score(rows, args, Path(args.output), device) if args.references
              else references(rows, Path(args.output), device))
    print(json.dumps({key: value for key, value in result.items() if key != "ids"}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
