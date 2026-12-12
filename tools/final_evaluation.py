"""Score a complete S2UT evaluation split and retain aligned inputs for paired inference."""
import argparse
import csv
from importlib.metadata import version
import json
import math
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from alignment_transfer_s2ut.data.manifest import load_manifest, manifest_hash
from alignment_transfer_s2ut.io import atomic_write, digest, file_hash, read_json, read_jsonl, write_json, write_jsonl
from alignment_transfer_s2ut.progress import progress


METRICS = ("asr_bleu", "asr_chrf", "blaser", "aux_bleu", "unit_error_rate")
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 12345


def evaluation_rows(manifest, split):
    rows = load_manifest(manifest, split, check_audio=False)
    if split not in ("dev", "test") or not rows:
        raise ValueError(f"final evaluation requires a nonempty Dev or Test split, requested {split}")
    return rows


def exact_ids(rows, ids):
    indexed = {row["pair_id"]: row for row in rows}
    if len(rows) != len(indexed) or set(indexed) != set(ids):
        raise ValueError("missing, unexpected or duplicate prediction IDs")
    return indexed


def legacy_asr(backup, predictions, scratch):
    """Read the original Dev report or the separate final ASR stage from PR #18."""
    if not backup:
        return None
    from alignment_transfer_s2ut.colab_runtime import runtime
    for receipt in sorted(Path(backup).glob("*/snapshot.json"), reverse=True):
        state = read_json(receipt)
        command = state["identity"]["command"]
        report = "dev-asr.json" if "dev-asr.json" in state["files"] else "dev-metrics.json"
        if (report not in state["files"] or "--asr-config" not in command
                or "--predictions" not in command
                or Path(command[command.index("--predictions") + 1]).resolve() != Path(predictions).resolve()):
            continue
        runtime().restore((receipt.parent, state), scratch)
        return scratch / report
    return None


def score_asr(args):
    from alignment_transfer_s2ut.evaluation.metrics import evaluate
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        split = getattr(args, "split", "dev")
        previous = None
        if split == "dev":
            for backup in (getattr(args, "previous_asr", None), args.legacy_backup):
                previous = legacy_asr(backup, args.predictions, Path(temp) / "legacy")
                if previous:
                    break
        return evaluate(SimpleNamespace(manifest=args.manifest, split=split, predictions=args.predictions,
                        units=None, asr_config=args.asr_config, device=args.device,
                        output=out / f"{split}-asr.json", resume=True, overwrite=False),
                        asr_cache=out / "hypotheses", previous_asr=previous)


def score_aux(args):
    import torch
    from direct_s2st.s2ut import bleu_monitor
    from direct_s2st.s2ut.multitask import read_tsv
    from direct_s2st.s2ut.paper_recipe import bleu_policy
    from alignment_transfer_s2ut.benchmark import load_native, read_record
    from alignment_transfer_s2ut.colab_runtime import native_inputs
    from transfer_bleu import GenerationFailure, classify_decoder, evaluation_model

    split = getattr(args, "split", "dev")
    rows = evaluation_rows(args.manifest, split)
    ids = [row["pair_id"] for row in rows]
    refs = {row["pair_id"]: row["en_text"] for row in rows}
    record = read_record(args.record, verify_data=False)
    root = Path(record["data"])
    for name, sha in record["prepared"]["files"].items():
        if (not name.endswith(".tsv") or split == "dev" and Path(name).name == "dev.tsv") and file_hash(root / name) != sha:
            raise ValueError(f"registered Aux-BLEU input changed: {name}")
    order = ids
    if split == "dev":
        from alignment_transfer_s2ut.data.manifest import speech_audio_path
        prepared = read_tsv(root / "dev.tsv", ("id", "src_audio", "src_n_frames", "tgt_audio", "tgt_n_frames"))
        if set(prepared) != set(ids):
            raise ValueError("prepared Aux-BLEU Dev IDs differ from manifest")
        order = list(prepared)
        if any(speech_audio_path(prepared[r["pair_id"]]["src_audio"], root) != Path(r["ja_audio"]) for r in rows):
            raise ValueError("prepared Aux-BLEU source audio differs from manifest")

    maximum = bleu_policy()["max_aux_tokens"]
    policy = dict(decoder="encoder-attached target_letter", search="greedy", max_aux_tokens=maximum,
                  precision="fp16" if record["config"]["common"]["fp16"] else "fp32")
    identity = dict(checkpoint_hash=record["checkpoint_hash"], manifest_hash=manifest_hash(rows), policy=policy,
                    implementation_sha256=file_hash(Path(bleu_monitor.__file__)))
    directory = Path(args.output)
    output = directory / f"{split}-aux.json"
    cache = directory / "hypotheses"
    if output.is_file():
        saved = read_json(output)
        if saved["identity"] != identity:
            raise ValueError("saved Aux-BLEU contract changed")
        return saved
    decode = classify_decoder(bleu_monitor.decode_characters, {
        "nonfinite auxiliary translation logits", "auxiliary decoding reached max_aux_tokens without EOS"})
    records = {}
    missing = []
    for index, key in enumerate(order):
        path = cache / (digest(key) + ".json")
        if path.is_file():
            saved = read_json(path)
            if saved["identity"] != digest(identity) or saved["row"]["pair_id"] != key:
                raise ValueError("saved auxiliary hypothesis contract changed")
            records[key] = saved["row"]
        else:
            missing.append((index, key, path))
    if missing:
        with native_inputs(), torch.inference_mode():
            state = load_native(record["checkpoint"])
            task, model = evaluation_model(record["config"], state["model"], args.device, load_dev=split == "dev")
            del state
            model.eval()
            if split == "test":
                # The registered Test TSV stays empty. Fairseq's S2S dataset inherits
                # this same acoustic frontend. Greedy decoding only needs sources.
                from fairseq.data.audio.speech_to_text_dataset import SpeechToTextDataset
                dataset = SpeechToTextDataset("test", False, task.data_cfg,
                    [r["ja_audio"] for r in rows], [1] * len(rows), ids=ids)
            else:
                dataset = task.dataset("dev")
            if len(dataset) != len(ids):
                raise ValueError("Aux-BLEU Fairseq dataset/ID mapping differs")
            dtype = next(model.parameters()).dtype
            for done, (index, key, path) in enumerate(missing, start=len(records) + 1):
                row = dict(pair_id=key, hypothesis="", status="failed", error=None)
                sample = bleu_monitor.source_sample(dataset, index, args.device, dtype)
                try:
                    row.update(hypothesis=decode(model, task, sample, maximum), status="success")
                except GenerationFailure as error:
                    row["error"] = str(error)
                records[key] = row
                write_json(path, {"identity": digest(identity), "row": row})
                progress("final Aux-BLEU", done, len(ids))
    result = dict(identity=identity, scoring=bleu_monitor.score(records, refs), rows=records)
    write_json(output, result)
    return result


def asr_scores(ids, refs, hypotheses, *, chrf):
    from sacrebleu.metrics import BLEU, CHRF
    if any(set(values) != set(ids) for values in (refs, hypotheses)):
        raise ValueError("ASR references and hypotheses must cover the same complete evaluation IDs")
    text, references = [hypotheses[key] for key in ids], [[refs[key] for key in ids]]
    metrics = {"asr_bleu": BLEU(tokenize="13a")}
    if chrf:
        metrics["asr_chrf"] = CHRF(char_order=6, word_order=0, beta=2)
    return {name: dict(score=metric.corpus_score(text, references).score, signature=str(metric.get_signature()),
                       samples=len(ids), sacrebleu=version("sacrebleu"))
            for name, metric in metrics.items()}


def paired_bootstrap(rows, *, samples=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED):
    """SacreBLEU p-values plus a percentile interval of the paired BLEU difference."""
    import numpy as np
    from sacrebleu.metrics import BLEU
    from sacrebleu.significance import PairedTest

    ids = [row["pair_id"] for row in rows]
    if not ids or len(ids) != len(set(ids)) or samples < 1:
        raise ValueError("paired bootstrap requires nonempty unique evaluation IDs and resamples")
    first = rows[0]["hypotheses"]
    methods = list(first)
    if "baseline" not in methods or len(methods) < 2 or any(set(row["hypotheses"]) != set(methods) for row in rows):
        raise ValueError("paired bootstrap requires Baseline and the same methods for every evaluation ID")
    methods = ["baseline", *[name for name in methods if name != "baseline"]]
    systems = [(name, [row["hypotheses"][name] for row in rows]) for name in methods]
    refs = [[row["reference"] for row in rows]]
    bleu = BLEU(tokenize="13a")
    with patch.dict("os.environ", {"SACREBLEU_SEED": str(seed)}):
        signatures, results = PairedTest(systems, {"BLEU": bleu}, refs, test_type="bs", n_samples=samples, n_jobs=1)()
    baseline = results["BLEU"][0]
    stats = np.asarray([bleu._extract_corpus_statistics(text, refs) for _, text in systems], dtype=np.int64)
    rng = np.random.default_rng(seed)
    diffs = np.empty((len(methods) - 1, samples))
    for offset in range(0, samples, 128):
        stop = min(offset + 128, samples)
        picked = rng.choice(len(ids), size=(stop - offset, len(ids)), replace=True)
        scores = np.array([[bleu._compute_score_from_stats(sums).score for sums in system[picked].sum(axis=1)]
                           for system in stats])
        diffs[:, offset:stop] = scores[1:] - scores[0]
    intervals = np.percentile(diffs, [2.5, 97.5], axis=1).T
    return [dict(method=name, baseline_asr_bleu=baseline.score, asr_bleu=result.score,
                 delta_asr_bleu=result.score - baseline.score, ci95=interval.tolist(),
                 p_value=1.0 if result.score == baseline.score and not differences.any() else result.p_value,
                 samples=len(ids), resamples=samples, seed=seed, test="SacreBLEU paired bootstrap, two-sided",
                 ci_method="paired difference percentile", signature=str(signatures["BLEU"]),
                 sacrebleu=version("sacrebleu"))
            for name, result, interval, differences in zip(methods[1:], results["BLEU"][1:], intervals, diffs, strict=True)]


def write_csv(path, rows, fields):
    import io
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows({name: row.get(name) for name in fields} for row in rows)
    atomic_write(path, lambda file: file.write(stream.getvalue().encode("utf-8")), overwrite=True)


def compare(args):
    split = getattr(args, "split", "dev")
    rows = evaluation_rows(args.manifest, split)
    ids = [row["pair_id"] for row in rows]
    refs = {row["pair_id"]: row["en_text"] for row in rows}
    manifest_sha = manifest_hash(rows)
    lock_path = getattr(args, "training_lock", None)
    training = read_json(lock_path) if lock_path else None
    corpus = None
    if split == "test":
        if not training or not args.release:
            raise ValueError("Test comparison requires the original training lock and verified Test release")
        corpus = read_json(args.release)
        registered_test = training["release_pairs"] - training["total_pairs"]
        if registered_test and (registered_test != len(rows) or
                                corpus["accepted_sha256"] != training["source_manifest_sha256"]):
            raise ValueError("Test data differs from the registered three-way release")
        if (corpus["training_source_sha256"] != training["source_manifest_sha256"]
                or corpus["training_lock_sha256"] != file_hash(lock_path)
                or corpus["manifest_hash"] != manifest_sha or corpus["counts"]["test"] != len(rows)):
            raise ValueError("Test release does not match the training lock or evaluation manifest")
    by_model, pairs = {}, []
    paired = [{"pair_id": key, "reference": refs[key], "hypotheses": {}} for key in ids]
    common = None
    shared_policies = {}
    if args.bootstrap and not args.asr_bleu:
        raise ValueError("paired bootstrap requires ASR-BLEU")
    if args.asr_bleu or args.chrf:
        if not args.asr_config or any(run[3] == "-" for run in args.run):
            raise ValueError("ASR scoring requires the same configuration and complete hypotheses for all conditions")
    if any(len({run[column] == "-" for run in args.run}) != 1 for column in range(2, 7)):
        raise ValueError("each selected metric must cover every comparison condition")
    for name, registration, prediction_file, asr_file, uer_file, aux_file, blaser_file in args.run:
        record = read_json(registration)
        if training and record["prepared"]["data_lock"]["common_dataset_lock_sha256"] != file_hash(lock_path):
            raise ValueError("registered model belongs to another training corpus")
        sha = record["checkpoint_hash"]
        predictions = exact_ids(read_jsonl(prediction_file) if prediction_file != "-" else [
            {"pair_id": key} for key in ids], ids)
        contracts = {(p.get("checkpoint_hash"), p.get("vocoder_hash"), digest(p.get("inference_config")))
                     for p in predictions.values()}
        if len(contracts) != 1 or prediction_file != "-" and (
                next(iter(contracts))[0] != sha or any(p.get("inference_beta") != 0 for p in predictions.values())):
            raise ValueError("final predictions differ from the registered teacher-free checkpoint")
        inference = predictions[ids[0]].get("inference_config")
        comparable = (inference, predictions[ids[0]].get("vocoder_hash"))
        if common is None:
            common = comparable
        elif common != comparable:
            raise ValueError("final conditions use different inference or Vocoder settings")
        record_method = record["method"]
        if name != record_method or name in by_model:
            raise ValueError("unexpected or duplicate final comparison method")
        results, hypotheses = {}, {}
        if asr_file != "-":
            saved = read_json(asr_file)
            contract = saved["evaluation_contract"]
            if (saved["checkpoint_hash"] != sha or contract["manifest_hash"] != manifest_sha
                    or contract["predictions_hash"] != file_hash(prediction_file)
                    or contract["asr_config_hash"] != file_hash(args.asr_config)):
                raise ValueError("ASR scores belong to different evaluation inputs")
            hypotheses = saved["asr_hypotheses"]
            results.update(asr_scores(ids, refs, hypotheses, chrf=args.chrf))
            for value in results.values():
                value["failures"] = 0
            if (not math.isclose(results["asr_bleu"]["score"], saved["asr_bleu"], abs_tol=1e-9)
                    or results["asr_bleu"]["signature"] != saved["bleu_signature"]):
                raise ValueError("stored ASR-BLEU could not be reproduced")
            if not args.asr_bleu:
                del results["asr_bleu"]
            for pair in paired:
                pair["hypotheses"][name] = hypotheses[pair["pair_id"]]
        aux, blaser = {}, {}
        for key, source in (("unit_error_rate", uer_file), ("aux_bleu", aux_file), ("blaser", blaser_file)):
            if source == "-":
                continue
            saved = read_json(source)
            identity = saved.get("identity", {**saved.get("evaluation_contract", {}),
                                             "checkpoint_hash": saved.get("checkpoint_hash")})
            if identity["checkpoint_hash"] != sha or identity["manifest_hash"] != manifest_sha:
                raise ValueError(f"{key} belongs to different evaluation inputs")
            if key == "unit_error_rate":
                if identity["predictions_hash"] != file_hash(prediction_file) or saved["samples"] != len(ids):
                    raise ValueError("UER belongs to different predictions")
                results[key] = dict(score=saved[key], samples=len(ids), failures=0)
            elif key == "aux_bleu":
                aux = saved["rows"]
                exact_ids(list(aux.values()), ids)
                if set(aux) != set(ids) or any(aux[k]["pair_id"] != k for k in ids):
                    raise ValueError("Aux-BLEU hypothesis keys disagree with evaluation IDs")
                results[key] = dict(saved["scoring"], score=saved["scoring"]["bleu"], policy=identity["policy"])
            else:
                if identity["predictions_hash"] != file_hash(prediction_file):
                    raise ValueError("BLASER belongs to different predictions")
                blaser = exact_ids(saved["rows"], ids)
                results[key] = dict(score=fmean(row["score"] for row in blaser.values()),
                                    policy=identity["policy"], samples=len(ids), failures=0)
            policy = (identity.get("policy"), identity.get("implementation_sha256"),
                      identity.get("unit_artifacts_hash"), identity.get("ref_hash"))
            if shared_policies.setdefault(key, policy) != policy:
                raise ValueError(f"conditions differ in {key} evaluation settings")
        for value in results.values():
            value["successes"] = value["samples"] - value["failures"]
        by_model[name] = dict(method=name, checkpoint_sha256=sha, checkpoint_updates=record["checkpoint_updates"],
                              training_budget=record["training_budget"], inference=inference,
                              vocoder_hash=predictions[ids[0]].get("vocoder_hash"),
                              metrics={key: results.get(key) for key in METRICS})
        for row in rows:
            key = row["pair_id"]
            p = predictions[key]
            pairs.append(dict(method=name, pair_id=key, source_text=row["ja_text"], reference_text=row["en_text"],
                              asr_hypothesis=hypotheses.get(key), aux_hypothesis=aux.get(key, {}).get("hypothesis"),
                              predicted_units=p.get("units"), generated_audio=p.get("en_audio"),
                              generated_audio_sha256=p.get("generated_audio_hash"),
                              blaser_score=blaser.get(key, {}).get("score"),
                              status=dict(units="success" if "units" in p else "not_run",
                                          waveform="success" if p.get("en_audio") else "not_run",
                                          asr="success" if key in hypotheses else "not_run",
                                          aux=aux.get(key, {}).get("status", "not_run"),
                                          blaser="success" if key in blaser else "not_run",
                                          uer="success" if uer_file != "-" else "not_run"),
                              aux_error=aux.get(key, {}).get("error")))
    statistics = paired_bootstrap(paired) if args.bootstrap else []
    out = Path(args.output)
    result = dict(split=split, samples=len(ids), sample_ids=ids, manifest_hash=manifest_sha,
                  training_corpus=training, evaluation_corpus=corpus or training,
                  revision=args.revision, asr_model=read_json_asr(args.asr_config), models=list(by_model.values()),
                  paired_bootstrap=statistics)
    write_jsonl(out / f"{split}-pairs.jsonl", pairs, overwrite=True)
    if any(pair["hypotheses"] for pair in paired):
        write_jsonl(out / f"{split}-asr-pairs.jsonl", paired, overwrite=True)
    write_csv(out / "comparison.csv",
              [dict(method=name, **{k: v["score"] if v else None for k, v in model["metrics"].items()})
               for name, model in by_model.items()], ("method", *METRICS))
    if statistics:
        write_csv(out / "paired-bootstrap.csv", statistics, tuple(statistics[0]))
    write_json(out / "comparison.json", result, overwrite=True)
    return {"samples": len(ids), "comparison": str(out / "comparison.json")}


def read_json_asr(path):
    if path:
        import yaml
        return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for command in ("asr", "aux", "compare", "bootstrap"):
        child = sub.add_parser(command)
        child.add_argument("--output", required=True)
        if command != "bootstrap":
            child.add_argument("--manifest", required=True)
            child.add_argument("--split", choices=("dev", "test"), default="dev")
        if command in ("asr", "aux"):
            child.add_argument("--device", default="cuda")
        if command == "asr":
            child.add_argument("--predictions", required=True)
            child.add_argument("--asr-config", required=True)
            child.add_argument("--legacy-backup")
            child.add_argument("--previous-asr")
        if command == "aux":
            child.add_argument("--record", required=True)
        if command == "compare":
            child.add_argument("--training-lock")
            child.add_argument("--release")
            child.add_argument("--run", nargs=7, action="append", required=True)
            child.add_argument("--revision", required=True)
            child.add_argument("--asr-config")
            for option in ("asr-bleu", "chrf", "bootstrap"):
                child.add_argument("--" + option, action="store_true")
        if command == "bootstrap":
            child.add_argument("--input", required=True)
    args = parser.parse_args()
    if args.action == "bootstrap":
        result = paired_bootstrap(read_jsonl(args.input))
        output = Path(args.output)
        write_csv(output / "paired-bootstrap.csv", result, tuple(result[0]))
        write_json(output / "paired-bootstrap.json", result, overwrite=True)
    else:
        result = {"asr": score_asr, "aux": score_aux, "compare": compare}[args.action](args)
        if args.action in ("asr", "aux"):
            result = {key: value for key, value in result.items() if key not in ("rows", "asr_hypotheses")}
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
