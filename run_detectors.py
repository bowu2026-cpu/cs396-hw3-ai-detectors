"""Run several open-source AI-text detectors on the ChatGPT-Detector-Bias dataset.

Writes results/scores.csv with one row per text and one P(AI) column per detector.
"""
import json
import os
import sys
import time

import pandas as pd
import torch
import torch.nn as nn
from transformers import (AutoConfig, AutoModel, AutoModelForSequenceClassification,
                          AutoTokenizer, PreTrainedModel)

torch.set_num_threads(os.cpu_count())
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH = 8


class DesklibAIDetectionModel(PreTrainedModel):
    """Architecture from the desklib model card: DeBERTa-v3 + mean pooling + 1 logit."""
    config_class = AutoConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = AutoModel.from_config(config)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    def forward(self, input_ids, attention_mask=None):
        hidden = self.model(input_ids, attention_mask=attention_mask)[0]
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return self.classifier(pooled)


# name -> (hub id, max tokens, how to turn model output into P(AI))
DETECTORS = {
    "desklib": ("desklib/ai-text-detector-v1.01", 768, "desklib"),
    "hello_simpleai": ("Hello-SimpleAI/chatgpt-detector-roberta", 512, "softmax_idx1"),
    "openai_roberta": ("openai-community/roberta-base-openai-detector", 512, "softmax_idx0"),
    "bert_pritam": ("pritamdeb68/BERTAIDetector", 512, "softmax_idx1"),
    "abuzaid_roberta": ("Abuzaid01/Ai_Human_text_detect", 512, "softmax_idx1"),
    "voi_380m": ("VoightKampffLabs/voi-slop-detect-380M", 512, "onnx"),
}


def load(hub_id, kind):
    tok = AutoTokenizer.from_pretrained(hub_id)
    if kind == "desklib":
        model = DesklibAIDetectionModel.from_pretrained(hub_id)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(hub_id)
    return tok, model.float().to(DEVICE).eval()


def score_onnx(texts, hub_id, max_len):
    """voi-380M needs custom remote code in PyTorch, so use its shipped ONNX graph."""
    import numpy as np
    import onnxruntime as ort
    from huggingface_hub import snapshot_download
    tok = AutoTokenizer.from_pretrained(hub_id)
    path = snapshot_download(hub_id, allow_patterns=["onnx/model.onnx*"])
    session = ort.InferenceSession(f"{path}/onnx/model.onnx")
    out = []
    for i in range(0, len(texts), BATCH):
        enc = tok(texts[i:i + BATCH], truncation=True, max_length=max_len,
                  padding=True, return_tensors="np")
        feed = {"input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64)}
        logits = session.run(["logits"], feed)[0].astype(np.float64)
        out.extend((1 / (1 + np.exp(-logits))).reshape(-1).tolist())
    return out


@torch.no_grad()
def score(texts, hub_id, max_len, kind):
    if kind == "onnx":
        return score_onnx(texts, hub_id, max_len)
    tok, model = load(hub_id, kind)
    out = []
    for i in range(0, len(texts), BATCH):
        enc = tok(texts[i:i + BATCH], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt").to(DEVICE)
        if kind == "desklib":
            enc.pop("token_type_ids", None)
        res = model(**enc)
        logits = res if torch.is_tensor(res) else res.logits
        logits = logits.float()
        if kind == "desklib":
            p = torch.sigmoid(logits).reshape(-1)
        else:
            p = torch.softmax(logits, -1)[:, 0 if kind == "softmax_idx0" else 1]
        out.extend(p.cpu().tolist())
    return out


def main():
    data = json.load(open("data/all_data.json", encoding="utf-8"))
    df = pd.DataFrame(data)
    df["label"] = (df["kind"] == "AI-Generated").astype(int)
    df.insert(0, "id", range(len(df)))
    os.makedirs("results", exist_ok=True)
    path = "results/scores.csv"
    if os.path.exists(path):
        old = pd.read_csv(path)
        for c in DETECTORS:
            if c in old:
                df[c] = old[c]
    names = sys.argv[1:] or list(DETECTORS)
    for name in names:
        if name in df:
            print("skip", name, flush=True)
            continue
        t = time.time()
        hub_id, max_len, kind = DETECTORS[name]
        df[name] = score(df["text"].tolist(), hub_id, max_len, kind)
        df.to_csv(path, index=False)
        print(f"{name}: done in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
