"""
Evaluate a released SRARef checkpoint on RefCOCOg (umd) or RefCOCO+ (unc) with spoken expressions.
Metric: accuracy at IoU >= 0.5 of the top-scoring box (also mean IoU).

    python tools/eval.py --ckpt checkpoints/srarref_refcocog.pth --dataset refcocog --split val
    python tools/eval.py --ckpt checkpoints/srarref_refcocoplus.pth --dataset refcocoplus --split testA
"""
import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from srarref import SRARef  # noqa: E402
from srarref.data import SpeechRefDataset  # noqa: E402

DATASETS = {  # annotation file, audio root, max seconds of speech
    "refcocog": ("data/annotations/refcocog-umd/instances_withid.json", "data/speech/refcocog-umd", 8.0),
    "refcocoplus": ("data/annotations/refcocoplus-unc/instances_withid.json", "data/speech/refcocoplus-unc", 6.0),
}


def box_iou(a, b):
    lt, rb = torch.maximum(a[:, :2], b[:, :2]), torch.minimum(a[:, 2:], b[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = lambda x: (x[:, 2] - x[:, 0]).clamp(min=0) * (x[:, 3] - x[:, 1]).clamp(min=0)
    return inter / (area(a) + area(b) - inter + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", choices=list(DATASETS), default="refcocog")
    ap.add_argument("--split", default="val", help="refcocog: val | test; refcocoplus: val | testA | testB")
    ap.add_argument("--img-root", default="data/images/train2014")
    ap.add_argument("--speaker", default="en-US-GuyNeural")
    ap.add_argument("--hubert-config", default="facebook/hubert-base-ls960",
                    help="Hugging Face id or local folder; only its config.json is read")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None, help="optional: write per-sample predictions (jsonl)")
    args = ap.parse_args()

    ann_file, audio_root, max_s = DATASETS[args.dataset]
    ds = SpeechRefDataset(ann_file, args.img_root, audio_root, args.split, args.speaker, max_s)
    if ds.multi:
        print(f"note: {ds.multi} annotations carry several expressions; the first one is evaluated")
    loader = DataLoader(ds, batch_size=args.batch, num_workers=args.workers, shuffle=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SRARef(hubert_config=args.hubert_config)
    state = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(state.get("state_dict", state), strict=True)
    model.to(device).eval()

    hits, ious, records = 0, [], []
    for b in tqdm(loader, desc=f"{args.dataset}/{args.split}"):
        boxes, scores = model(b["img"].to(device), b["audio"].to(device), b["audio_len"].to(device))
        top = boxes[torch.arange(boxes.shape[0]), scores.argmax(1)].cpu()
        iou = box_iou(top, b["gt_box"])
        hits += int((iou >= 0.5).sum()); ious += iou.tolist()
        if args.out:
            for i in range(len(iou)):
                records.append(dict(ann_id=int(b["ann_id"][i]), expression=b["expression"][i], iou=round(float(iou[i]), 4),
                                    pred_box=[round(float(x), 1) for x in top[i]], gt_box=[round(float(x), 1) for x in b["gt_box"][i]]))
    n = len(ious)
    print(json.dumps({"dataset": args.dataset, "split": args.split, "speaker": args.speaker, "n": n,
                      "Acc@0.5": round(100.0 * hits / n, 2), "mIoU": round(100.0 * sum(ious) / n, 2)}))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
