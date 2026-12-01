# CS396 HW3: AI-text detector evaluation

Evaluates six open-source AI-text detectors on the
[ChatGPT-Detector-Bias](https://huggingface.co/datasets/WxWx/ChatGPT-Detector-Bias)
dataset (Liang et al., 2023): 749 texts, 306 human-written and 443 AI-generated.

| file | purpose |
|---|---|
| `run_detectors.py` | scores every text with each detector, writes `results/scores.csv` (P(AI) per detector) |
| `evaluate.py` | overall metrics, per-subset flag rates, native vs non-native FPR; writes `results/summary.csv`, `results/by_subset.csv`, `results/errors.csv` |
| `step4_flip.py` | greedy search that deletes up to two words to flip a detector's decision; writes `results/step4_flips.csv` and `results/step4_examples.txt` |
| `data/all_data.json` | the dataset, downloaded from the Hugging Face Hub |

Detectors: `desklib/ai-text-detector-v1.01`, `Hello-SimpleAI/chatgpt-detector-roberta`,
`openai-community/roberta-base-openai-detector`, `pritamdeb68/BERTAIDetector`,
`Abuzaid01/Ai_Human_text_detect`, `VoightKampffLabs/voi-slop-detect-380M` (run through its
shipped ONNX graph).

Decision threshold is 0.5, except voi-380M, which uses the `flag_min` cut (0.4256) from its
`bands.json`. "Real TOEFL" essays are treated as non-native writing; "Real College Essays"
and "Real CS224N" as native.

```
pip install torch transformers pandas scikit-learn onnxruntime
python run_detectors.py      # about 15 minutes on CPU
python evaluate.py
```
