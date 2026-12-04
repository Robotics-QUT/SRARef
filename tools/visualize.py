"""
Draw qualitative results from the per-sample predictions written by tools/eval.py --out.

Each panel: the image with the ground-truth box (green) and the predicted box (red, dashed if IoU < 0.5),
the spoken expression on top and its waveform underneath. Panels are saved one per file and, with --grid,
also combined into one figure (e.g. for the README).

    python tools/eval.py --ckpt checkpoints/srarref_refcocog.pth --dataset refcocog --split val --out outputs/val.jsonl
    python tools/visualize.py --pred outputs/val.jsonl --dataset refcocog --split val --n 8 --grid assets/qualitative.jpg
    python tools/visualize.py --pred outputs/val.jsonl --dataset refcocog --split val --ann-ids 123 456 --out-dir outputs/vis
    python tools/visualize.py --pred outputs/val.jsonl --dataset refcocog --split val --ann-ids 123 --teaser assets/teaser.jpg
"""
import argparse
import json
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from srarref.data import audio_name, read_wav  # noqa: E402

DATASETS = {
    "refcocog": ("data/annotations/refcocog-umd/instances_withid.json", "data/speech/refcocog-umd"),
    "refcocoplus": ("data/annotations/refcocoplus-unc/instances_withid.json", "data/speech/refcocoplus-unc"),
}
GREEN, RED = (46, 204, 64), (231, 76, 60)


def font(size):
    for f in ("DejaVuSans.ttf", "/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def wrap(draw, text, fnt, width):
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=fnt) <= width or not cur:
            cur = t
        else:
            lines.append(cur); cur = w
    return lines + ([cur] if cur else [])


def dashed_rect(draw, box, color, width, dash=12):
    x1, y1, x2, y2 = box
    for (a, b) in [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]:
        n = max(int(np.hypot(b[0] - a[0], b[1] - a[1]) // dash), 1)
        for i in range(0, n, 2):
            p = (a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n)
            q = (a[0] + (b[0] - a[0]) * min(i + 1, n) / n, a[1] + (b[1] - a[1]) * min(i + 1, n) / n)
            draw.line([p, q], fill=color, width=width)


def boxed_image(rec, ann, img_root, box_w, box_h, img_size=392, tight=False):
    """Image fitted (aspect kept) and centred in a box_w x box_h white canvas; boxes mapped to that canvas.
    tight=True: no canvas, the fitted image itself."""
    img = Image.open(os.path.join(img_root, "COCO_train2014_%012d.jpg" % ann["image_id"])).convert("RGB")
    w, h = img.size
    s = min(box_w / w, box_h / h)
    if tight:
        s = min(s, 1.0)                                          # never upsample: keep the original sharpness
    nw, nh = int(round(w * s)), int(round(h * s))
    ox, oy = ((box_w - nw) // 2, (box_h - nh) // 2) if not tight else (0, 0)
    canvas = Image.new("RGB", (box_w, box_h) if not tight else (nw, nh), "white")
    canvas.paste(img.resize((nw, nh), Image.LANCZOS), (ox, oy))
    back = np.array([w / img_size, h / img_size] * 2) * s          # eval.py boxes live in the img_size x img_size frame
    off = np.array([ox, oy, ox, oy])
    return canvas, (np.array(rec["gt_box"]) * back + off).tolist(), (np.array(rec["pred_box"]) * back + off).tolist()


def waveform(draw, wav, x0, y0, width, height, color=(90, 110, 160)):
    seg = np.array_split(np.abs(wav), width)
    amp = np.array([x.max() if len(x) else 0.0 for x in seg]); amp = amp / (amp.max() + 1e-6)
    mid = y0 + height / 2
    for i, a in enumerate(amp):
        draw.line([(x0 + i, mid - a * height / 2), (x0 + i, mid + a * height / 2)], fill=color)


def panel(rec, ann, img_root, audio_dir, speaker, width=640, img_size=392):
    img, gt, pred = boxed_image(rec, ann, img_root, width, int(width * 0.75), img_size)
    d = ImageDraw.Draw(img)
    lw = max(3, width // 160)
    d.rectangle(gt, outline=GREEN, width=lw)
    (d.rectangle(pred, outline=RED, width=lw) if rec["iou"] >= 0.5 else dashed_rect(d, pred, RED, lw))

    fnt = font(max(16, width // 32))
    lines = wrap(d, '"' + rec["expression"].strip() + '"', fnt, width - 24)
    lh = int(fnt.size * 1.35)
    top_h = 16 + lh * len(lines)
    wave_h = max(60, width // 9)
    out = Image.new("RGB", (width, top_h + img.size[1] + wave_h + 12), "white")
    od = ImageDraw.Draw(out)
    for i, l in enumerate(lines):
        od.text((12, 8 + i * lh), l, fill=(20, 20, 20), font=fnt)
    out.paste(img, (0, top_h))
    # waveform strip
    try:
        wav = read_wav(os.path.join(audio_dir, audio_name(rec["ann_id"], rec["expression"], speaker)))
        waveform(od, wav, 12, top_h + img.size[1] + 6, width - 24, wave_h)
    except Exception as e:  # missing audio only removes the waveform
        print(f"[warn] no waveform for {rec['ann_id']}: {e}")
    return out


def teaser(rec, ann, img_root, audio_dir, speaker, max_w=800, max_h=480):
    """Inputs (spoken expression above the image) -> SRARef -> predicted box."""
    out_img, _, pred = boxed_image(rec, ann, img_root, max_w, max_h, tight=True)
    ow, oh = out_img.size
    ImageDraw.Draw(out_img).rectangle(pred, outline=RED, width=max(4, ow // 130))
    U = ow / 100.0                                                  # layout unit: 1% of the output width
    pad, gap = int(4 * U), int(3 * U)
    fnt = font(max(16, int(3.2 * U)))
    # left column: speech (waveform + text) above the input image
    lw = int(62 * U)
    in_img, _, _ = boxed_image(rec, ann, img_root, lw, 10 ** 6, tight=True)
    in_img = in_img.resize((lw, int(round(oh * lw / ow))), Image.LANCZOS)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    lines = wrap(probe, '"' + rec["expression"].strip() + '"', fnt, lw)
    line_h = int(fnt.size * 1.3)
    wave_h = int(14 * U)
    left_h = wave_h + gap // 2 + line_h * len(lines) + gap + in_img.size[1]
    # model block
    mw, mh = int(30 * U), int(22 * U)
    arrow = int(9 * U)
    W = pad + lw + arrow + mw + arrow + ow + pad
    H = pad + max(left_h, oh, mh) + pad
    out = Image.new("RGB", (W, H), "white")
    od = ImageDraw.Draw(out)
    cy = H // 2
    # left column
    x, y = pad, pad + (H - 2 * pad - left_h) // 2
    wav = read_wav(os.path.join(audio_dir, audio_name(rec["ann_id"], rec["expression"], speaker)))
    waveform(od, wav, x, y, lw, wave_h)
    y += wave_h + gap // 2
    for l in lines:
        od.text((x, y), l, fill=(20, 20, 20), font=fnt); y += line_h
    y += gap
    out.paste(in_img, (x, y))
    # SRARef block
    mx = pad + lw + arrow
    od.rounded_rectangle([mx, cy - mh // 2, mx + mw, cy + mh // 2], radius=int(3 * U), fill=(235, 240, 250),
                         outline=(90, 110, 160), width=max(2, int(0.5 * U)))
    big = font(max(20, int(5 * U)))
    tw = od.textlength("SRARef", font=big)
    od.text((mx + mw / 2 - tw / 2, cy - big.size * 0.62), "SRARef", fill=(40, 60, 120), font=big)
    aw, ah = max(3, int(0.6 * U)), max(10, int(1.8 * U))
    for xa, xb in [(pad + lw + int(1.5 * U), mx - int(1.5 * U)), (mx + mw + int(1.5 * U), mx + mw + arrow - int(1.5 * U))]:
        od.line([(xa, cy), (xb - ah, cy)], fill=(90, 90, 90), width=aw)
        od.polygon([(xb, cy), (xb - ah * 1.6, cy - ah * 0.8), (xb - ah * 1.6, cy + ah * 0.8)], fill=(90, 90, 90))
    # output
    out.paste(out_img, (mx + mw + arrow, cy - oh // 2))
    return out

def grid(panels, cols, pad=16):
    cols = min(cols, len(panels))
    rows = (len(panels) + cols - 1) // cols
    cw = max(p.size[0] for p in panels)
    rh = [max(p.size[1] for p in panels[r * cols:(r + 1) * cols]) for r in range(rows)]
    out = Image.new("RGB", (cols * cw + (cols + 1) * pad, sum(rh) + (rows + 1) * pad), "white")
    y = pad
    for r in range(rows):
        for c, p in enumerate(panels[r * cols:(r + 1) * cols]):
            out.paste(p, (pad + c * (cw + pad), y))
        y += rh[r] + pad
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="jsonl written by tools/eval.py --out")
    ap.add_argument("--dataset", choices=list(DATASETS), default="refcocog")
    ap.add_argument("--split", default="val")
    ap.add_argument("--img-root", default="data/images/train2014")
    ap.add_argument("--speaker", default="en-US-GuyNeural")
    ap.add_argument("--ann-ids", type=int, nargs="*", default=None, help="draw exactly these annotations")
    ap.add_argument("--n", type=int, default=8, help="otherwise: N random correct predictions")
    ap.add_argument("--include-misses", action="store_true", help="sample from all predictions, not only correct ones")
    ap.add_argument("--min-words", type=int, default=5, help="sample only expressions with at least this many words")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--out-dir", default="outputs/vis")
    ap.add_argument("--grid", default=None, help="also save all panels in one image, e.g. assets/qualitative.jpg")
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--teaser", default=None, help="save a speech -> SRARef -> box figure of the FIRST selected sample, e.g. assets/teaser.jpg")
    args = ap.parse_args()

    ann_file, audio_root = DATASETS[args.dataset]
    anns = {a["id"]: a for a in json.load(open(ann_file))[args.split]}
    recs = [json.loads(l) for l in open(args.pred)]
    if args.ann_ids:
        by_id = {r["ann_id"]: r for r in recs}
        recs = [by_id[i] for i in args.ann_ids if i in by_id]
    else:
        pool = [r for r in recs if (args.include_misses or r["iou"] >= 0.5) and len(r["expression"].split()) >= args.min_words]
        random.Random(args.seed).shuffle(pool)
        recs = pool[: args.n]
    os.makedirs(args.out_dir, exist_ok=True)
    panels = []
    for r in recs:
        p = panel(r, anns[r["ann_id"]], args.img_root, os.path.join(audio_root, args.split), args.speaker, args.width)
        p.save(os.path.join(args.out_dir, f"{r['ann_id']}.jpg"), quality=92)
        panels.append(p)
    print(f"{len(panels)} panels -> {args.out_dir}")
    if args.grid and panels:
        os.makedirs(os.path.dirname(args.grid) or ".", exist_ok=True)
        grid(panels, args.cols).save(args.grid, quality=90)
        print("grid ->", args.grid)
    if args.teaser and recs:
        os.makedirs(os.path.dirname(args.teaser) or ".", exist_ok=True)
        r = recs[0]
        t = teaser(r, anns[r["ann_id"]], args.img_root, os.path.join(audio_root, args.split), args.speaker)
        t.save(args.teaser, **({"quality": 95, "subsampling": 0} if args.teaser.lower().endswith((".jpg", ".jpeg")) else {}))
        print("teaser ->", args.teaser)


if __name__ == "__main__":
    main()
