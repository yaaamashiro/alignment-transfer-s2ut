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
