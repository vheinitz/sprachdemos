"""Modellklassen für die audEERING-wav2vec2-Modelle (Alter/Geschlecht, Emotion).

Die Modelle liegen auf Hugging Face ohne passende Standard-Klasse in transformers; die
Model Cards geben die Köpfe als Python-Code an. Hier nachgebaut: wav2vec2-Encoder →
Mittelwert über die Zeit → kleiner Kopf (Dense + tanh + Linear).
  * age-gender: Kopf "age" (1 Wert, 0..1 ≙ 0..100 Jahre), Kopf "gender" (3 Klassen
    female/male/child, softmax)
  * emotion-msp-dim: Kopf "classifier" mit 3 Werten arousal, dominance, valence (~0..1)
Geladen wird nur aus dem Cache bzw. einmalig herunter (IPv4-Workaround über common).
Lizenz der Modelle: CC BY-NC-SA 4.0 (nur nicht-kommerziell) – siehe Model Cards.
"""
from __future__ import annotations

import numpy as np

import common  # noqa: F401 – aktiviert _ipv4 für den Download
import torch
from torch import nn
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model, Wav2Vec2PreTrainedModel

AGE_GENDER = "audeering/wav2vec2-large-robust-24-ft-age-gender"
EMOTION = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"


class ModelHead(nn.Module):
    def __init__(self, config, num_labels):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, num_labels)

    def forward(self, x):
        return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))


class AgeGenderModel(Wav2Vec2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.wav2vec2 = Wav2Vec2Model(config)
        self.age = ModelHead(config, 1)
        self.gender = ModelHead(config, 3)
        self.post_init()

    def forward(self, input_values):
        h = self.wav2vec2(input_values)[0].mean(dim=1)
        return self.age(h), torch.softmax(self.gender(h), dim=1)


class EmotionModel(Wav2Vec2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.wav2vec2 = Wav2Vec2Model(config)
        self.classifier = ModelHead(config, config.num_labels)
        self.post_init()

    def forward(self, input_values):
        return self.classifier(self.wav2vec2(input_values)[0].mean(dim=1))


def load(repo, cls):
    common.say(f"Lade {repo} …")
    try:
        fe = Wav2Vec2FeatureExtractor.from_pretrained(repo, local_files_only=True)
        model = cls.from_pretrained(repo, local_files_only=True)
    except OSError:
        fe = Wav2Vec2FeatureExtractor.from_pretrained(repo)
        model = cls.from_pretrained(repo)
    model.eval()
    common.say(f"  {sum(p.numel() for p in model.parameters()) / 1e6:.0f} Mio. Parameter")
    return fe, model


def inputs(fe, audio: np.ndarray):
    x = fe(audio, sampling_rate=common.SR, return_tensors="pt")["input_values"]
    return x
