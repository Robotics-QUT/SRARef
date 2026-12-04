"""Evaluation data: RefCOCOg (umd) / RefCOCO+ (unc) annotations in the SeqTR/PropVG format plus TTS speech.

    annotations : {split: [{"id", "image_id", "bbox": [x, y, w, h], "expressions": [...]}, ...]}
    images      : <img_root>/COCO_train2014_<image_id:012d>.jpg
    speech      : <audio_root>/<split>/<ann id>_<md5(expression)[:10]>_<speaker>.wav   (tools/tts_generate.py)
"""
import hashlib
import json
import os

import cv2
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def audio_name(ann_id, text, speaker):
    return f"{ann_id}_{hashlib.md5(text.strip().lower().encode()).hexdigest()[:10]}_{speaker}.wav"


def read_wav(path, sr=16000):
    wav, file_sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if file_sr != sr:
        import torchaudio.functional as AF
        wav = AF.resample(torch.from_numpy(wav), file_sr, sr).numpy()
    return wav


class SpeechRefDataset(Dataset):
    def __init__(self, ann_file, img_root, audio_root, split, speaker="en-US-GuyNeural", max_seconds=8.0,
                 img_size=392, sr=16000):
        self.anns = json.load(open(ann_file))[split]
        self.img_root, self.audio_root, self.split, self.speaker = img_root, audio_root, split, speaker
        self.max_len, self.img_size = int(max_seconds * sr), img_size
        self.sr = sr
        self.multi = sum(len(a["expressions"]) > 1 for a in self.anns)

    def __len__(self):
        return len(self.anns)

    def __getitem__(self, i):
        ann = self.anns[i]
        expr = ann["expressions"][0]
        # image: BGR -> bilinear resize to img_size x img_size -> RGB -> ImageNet normalisation
        img = cv2.imread(os.path.join(self.img_root, "COCO_train2014_%012d.jpg" % ann["image_id"]), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        img = (cv2.cvtColor(img, cv2.COLOR_BGR2RGB) - MEAN) / STD
        # ground-truth box in the resized frame
        x, y, bw, bh = ann["bbox"]
        box = np.array([x, y, x + bw, y + bh], dtype=np.float64)
        box[0::2] = np.clip(box[0::2], 0, w - 1)
        box[1::2] = np.clip(box[1::2], 0, h - 1)
        box = box * np.array([self.img_size / w, self.img_size / h] * 2, dtype=np.float32)
        # speech: peak normalisation, at most max_seconds, zero padding
        path = os.path.join(self.audio_root, self.split, audio_name(ann["id"], expr, self.speaker))
        wav = read_wav(path, self.sr)
        wav = (wav / (np.abs(wav).max() + 1e-6))[: self.max_len]
        audio = np.zeros(self.max_len, dtype=np.float32)
        audio[: len(wav)] = wav
        return dict(img=torch.from_numpy(img.transpose(2, 0, 1).copy()), audio=torch.from_numpy(audio),
                    audio_len=torch.tensor(len(wav)), gt_box=torch.from_numpy(box.astype(np.float32)),
                    ann_id=ann["id"], expression=expr)
