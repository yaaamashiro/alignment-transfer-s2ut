# Final direct speech-to-speech evaluation

Open [evaluate.ipynb](../notebooks/colab/evaluate.ipynb) from the notebook release and select an L4 runtime. In **Experiment and conditions to evaluate**, use the settings below for the completed Japanese-to-English experiment.

| Setting | Value |
|---|---|
| `EXPERIMENT_ID` | `experiment-001` |
| `TRANSFER_METRIC_PROFILE` | `v3` |
| `TRANSFER_EXPERIMENT_ID` | `transfer-fixed-v2` |
| `DATA_CONFIG` | `configs/data/kokoro_jparacrawl.example.yaml` |
| `EVALUATION_SPLIT` | `test` (default) or `dev` |
| `TEST_CORPUS_ROOT` | Optional override. When blank, use `test_corpus_root` from YAML if set, otherwise the original `CORPUS_ROOT` |
| `EVALUATE_S2UT`, `COMPARE_DISTILLATION` | On |
| `EVALUATE_CASCADE` | Off by default. Enable for the additional speech baseline |
| `COMPARE_ANNEALED_DISTILLATION`, `COMPARE_MASK_DISTILLATION` | Off unless the corresponding run is complete |
| `GENERATE_WAVEFORMS` | On for the first audio evaluation |
| `ASR_BLEU`, `ASR_CHRF`, `BLASER`, `AUX_BLEU`, `UER`, `PAIRED_BOOTSTRAP` | On |
| `BACKFILL_TRANSFER_BLEU`, `SYNC_SAVED_TRANSFER_BLEU`, `EVALUATE_T2TT_EXTERNAL` | Off |

Both workflows require a complete `manifests/releases/{accepted.jsonl,summary.json}` for Test. An absent or empty Test split stops evaluation. Select `dev` explicitly for development evaluation.

- **Standard Train/Dev/Test release.** Use the same corpus root for training and evaluation. Leave both Test overrides blank. Registration hashes the entire accepted manifest, including Test, but exports only Train and Dev. Set `expected_pairs` to their combined accepted count or leave it null. Evaluation verifies the complete byte stream, including original ordering and every Test row, and records separate Train/Dev and Test hashes. No migration metadata is required.
- **Train/Dev checkpoint with Test appended.** Keep the original training paths. The example sets `test_corpus_root` to `/content/drive/MyDrive/ja-en-direct-s2st-corpus/migration-add-test`. The accepted Train/Dev prefix must match the restored training lock. For migrated releases the loader also checks the published hashes, split identities and Test provenance before staging WAVs from `test-only/audio/16k`.

Train supplies the parameter updates, vocabulary fitting and calibration batches. Dev supplies validation and checkpoint selection. The text teacher can retain the complete input identity while fitting tokenizers on Train and selecting on Dev. The training notebook extracts attention from the exported Train/Dev speech subset with the original teacher manifest supplied for split verification.

Test uses the pinned frontend with the original dictionaries. Only UER needs reference units, extracted for Test with the registered HuBERT and KM100 configuration. No teacher, training, vocabulary fitting or checkpoint selection runs. Training BLEU backfill still uses Dev.

Run all cells and authorize Drive and GitHub access during setup. The notebook restores the registered `checkpoint_best.pt` for each completed 400,000-update condition and runs source-only inference on all accepted pairs in the selected split. The checkpoint selected as best may have an earlier update number. The report records that number and the checkpoint SHA-256. Baseline-only evaluation is available with the transfer switches and paired bootstrap off.

## Cascade

Keep the settings above and enable `EVALUATE_CASCADE` for a joint comparison. For Cascade alone, turn off `EVALUATE_S2UT` and `PAIRED_BOOTSTRAP`. The notebook skips S2UT registrations, checkpoints, HuBERT and prepared Fairseq data. It uses the original common dataset lock and either the verified Test release or the published speech manifest and Dev WAV packs. Select at least one of ASR-BLEU, ASR-chrF and BLASER. Aux-BLEU and UER remain null for Cascade. Paired bootstrap retains the original S2UT comparisons.

The independent inference environments use these pinned sources.

| Stage | Implementation and assets |
|---|---|
| Japanese transcription | Benchmark `b0c0580b48a77f0113618438c60eb1f23c420e71` WhisperASR with the Whisper revision below |
| Translation | Same benchmark NllbTranslator with `facebook/nllb-200-distilled-600M` at `f8d333a098d19b4fd9a8b18f94170487ad3f821d`, `jpn_Jpan` → `eng_Latn` |
| English synthesis | Corpus `fd1a93049f997a0ef0640752e05aaa5e277d0e2c` KokoroBackend, `hexgrad/Kokoro-82M` at `f3ff3571791e39611d31c381e3a41a3af07b4987`, Kokoro 0.9.4, af_heart, speed 1.0, FP32, SoXR HQ, 16 kHz mono PCM16 |

Run all cells on L4. New inference uses separate Python 3.12 environments for ASR/MT and Kokoro, with a shared Hugging Face cache and no inherited alignment PYTHONPATH during package checks. English evaluation ASR runs in the original alignment environment. BLASER uses the same SONAR environment and shared reference embeddings as S2UT. No corpus QC is applied to generated speech. Empty source transcription, empty translation and synthesis failures are retained in the per-pair JSONL. They contribute empty hypotheses to both text metrics. If any audio is missing, full BLASER is null and the report records the successful-only mean and counts separately.

The notebook publishes separate `final-cascade-<scope>-*` stages under the experiment's Drive `stages/` directory for ASR, MT, TTS, evaluation ASR, BLASER and comparison. Rerun with unchanged settings after interruption. With Cascade enabled, set `GENERATE_WAVEFORMS=False` and disable external T2TT for CPU restoration. All requested GPU stages, including S2UT inference, Test units, ASR, Aux and SONAR/BLASER when selected, must already be published. A fresh VM recreates missing interpreter environments without installing inference models. The original resolved Python path and binary hash must match the receipt. If the Python build changed, restore the original build before retrying. Missing stages stop restoration before inference. The comparison can still aggregate saved hypotheses and scores on CPU. New generation installs espeak-ng, build-essential and CMake before Kokoro setup. The comparison contains `comparison.json`, `comparison.csv` and `<split>-cascade-pairs.jsonl`. Each S2UT comparison summary is scoped by revision to avoid overwriting earlier reports.

For `experiment-001` and `test-43ec0be4e510877df2e3`, the notebook uses a read-only importer for the six completed `cascade-kokoro-<scope>-*` stages. It pins the original receipt hashes, verifies the consolidated ZIPs, audio members, upstream identities, ordered IDs and evaluator inputs, then recomputes corpus scores and the speech-score mean from saved results. It stops on mismatch. Original WAVs remain in the TTS ZIP. No temporary script is executed. The resulting comparison is published separately. In a joint run S2UT uses its own saved stages.

## Scoring

| Metric | Definition and data |
|---|---|
| **ASR-BLEU ↑** | Primary endpoint. Existing native Fairseq unit generation and official Fairseq LJSpeech Unit HiFi-GAN, followed by `openai/whisper-large-v3-turbo` at `60be3615a4d667e1258e8ad29130467587c489aa`, with English transcription. The existing final evaluator sends raw Whisper text and manifest references to case-sensitive SacreBLEU 2.5.1 with tokenizer 13a and exponential smoothing. |
| **ASR-chrF ↑** | Corpus-level SacreBLEU 2.5.1 chrF on the exact same hypotheses and references. Character order 6, word order 0, β=2 and default whitespace and epsilon-smoothing options. The score and signature are saved. |
| **BLASER 2.0 ↑** | Arithmetic mean of reference-based per-utterance scores. SONAR produces a 1,024-dimensional embedding for each of the Japanese source, generated English and reference English WAVs. The model receives `src`, `mt` and `ref` by name. Scores use the model's native scale. |
| **Aux-BLEU ↑** | The pinned benchmark's free-running, greedy, encoder-attached `target_letter` Decoder and 256-token limit, with the same model precision and benchmark English normalization as the training monitor. The final evaluation uses all selected IDs. A recognized decoder failure contributes an empty hypothesis. |
| **UER ↓** | Existing corpus total edit distance divided by total reference reduced units. |

The two BLEU columns have separate normalization policies. The paper and implementation references are [Lee et al.](https://aclanthology.org/2022.acl-long.235/), [UnitY](https://aclanthology.org/2023.acl-long.872/), [ComSpeech](https://aclanthology.org/2024.acl-long.392/), [BLASER](https://aclanthology.org/2023.acl-long.504/), [BLASER 2.0](https://aclanthology.org/2024.findings-emnlp.943/), and [SacreBLEU 2.5.1](https://github.com/mjpost/sacrebleu/tree/v2.5.1).

### Speech-only BLASER inputs

The model cards and pipeline come from [SONAR v0.4.0](https://github.com/facebookresearch/SONAR/tree/9c2812289f6a9ba9492e431f6160c7f59224b5c1). The Japanese and English encoders are `sonar_speech_encoder_jpn` and `sonar_speech_encoder_eng`. Use Meta's [official Fairseq2-native weights](https://huggingface.co/facebook/SONAR/tree/a551c586dcf4a49c8fd847de369412d556a7f2f2/fairseq2_native) at commit `a551c586dcf4a49c8fd847de369412d556a7f2f2`. The score uses `blaser_2_0_ref` at commit `0e63d1c3d168ad9bbbe8109e3586d2908975bdc9`. All three LFS SHA-256 values are checked and saved. [Official reference model card](https://huggingface.co/facebook/blaser-2.0-ref/tree/0e63d1c3d168ad9bbbe8109e3586d2908975bdc9)

Audio is loaded locally, averaged to mono and resampled to 16 kHz when needed. The pipeline scores four utterances at a time. The Japanese source and English reference embeddings are computed once, published and reused across conditions. The notebook runs SONAR in a separate environment with Fairseq2 0.4.0, PyTorch 2.6.0 and CUDA 12.4 wheels. It closes Fairseq and Whisper subprocesses before loading SONAR. The two encoder downloads total about 5.5 GB. Budget local disk for the models, the separate runtime and existing evaluation artifacts.

### Paired bootstrap

The test aligns all conditions by pair ID and uses the same resampled sentence indices for Baseline and each treatment. SacreBLEU 2.5.1 supplies the two-sided paired-bootstrap p-value. The 95% interval uses the 2.5th and 97.5th percentiles of the **signed difference** over 10,000 resamples with seed 12345. When the difference is identically zero across resamples and on the original data, the report gives `p=1`. The inference concerns variation across evaluation examples. Training-seed variability requires independent runs.

## Save, resume and rerun statistics

The notebook prints the local comparison directory and the corresponding Drive stage. The latter is under `alignment-transfer-s2ut-data/<experiment>/stages/`. Test stage names contain `test-<release digest>` and use independent backups. Test WAV packs live under `<experiment>/test-wav-packs`. The report binds the local evaluation manifest hash, release hashes, original training identity and each checkpoint independently. Dev retains its original prediction stages and uses a separate score directory. Substitute `dev` for `test` in the filenames below for Dev. The verified ZIP publisher saves `comparison.json`, `comparison.csv`, `paired-bootstrap.csv` when enabled, and `test-pairs.jsonl` with the original text, hypotheses, units, artifact hashes, audio paths, BLASER scores and status or failure reasons. `test-asr-pairs.jsonl` contains the paired input for statistics. The generated WAVs are retained once in each inference stage, with the matching `test-predictions.jsonl`. ASR and Aux hypotheses, BLASER embeddings and scores are checkpointed by their evaluation stages.

After a disconnect, reopen the same notebook revision with the same experiment and settings and run all cells again. A published inference stage restores the WAVs without regenerating them. A verified older full Dev ASR stage can supply its saved hypotheses if it used the exact predictions, checkpoint, manifest and ASR configuration. Finished component stages are reused. Interrupted ASR, Aux and BLASER use any verified per-sample results that reached a snapshot and retry pending samples. An environment, ASR, synthesis or BLASER failure stops that stage. Completed Aux reports retain known decoder failures in the full selected denominator and record their reasons.

To rerun statistics alone on a CPU, restore the comparison snapshot (or extract `test-asr-pairs.jsonl` from the ZIP after checking its receipt SHA-256 and the member SHA-256). From the released source checkout run the following with the evaluation Python dependencies.

```sh
python tools/final_evaluation.py bootstrap --input test-asr-pairs.jsonl --output bootstrap
```

This writes `paired-bootstrap.json` and `paired-bootstrap.csv`. The input contains the paired hypotheses and references, so this command needs neither Fairseq nor a checkpoint.
