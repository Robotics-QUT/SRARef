# SRARef: Speech–image region-level alignment for referring expression comprehension

SRARef localizes the object described by a **spoken** referring expression, directly from the waveform and the image,
without any transcript.

<p align="center"><img src="assets/teaser.png" width="100%"></p>

This repository currently provides the **inference code** for evaluation; the trained checkpoints are coming soon.
The training code will be released after the paper is published.

## Results (Acc@0.5)

| | RefCOCOg val | RefCOCOg test | RefCOCO+ val | RefCOCO+ testA | RefCOCO+ testB |
|---|---|---|---|---|---|
| SRARef | 77.82 | 76.31 | 76.08 | 82.59 | 66.84 |

Speech is synthesized with edge-tts; the evaluation speaker is `en-US-GuyNeural`.

## Qualitative results

RefCOCOg val. Green: ground truth; red: SRARef prediction. The waveform is the input; the text is shown for reference only.

<table>
<tr>
<td><img src="assets/61335.jpg"></td>
<td><img src="assets/1156945.jpg"></td>
<td><img src="assets/2175344.jpg"></td>
</tr>
<tr>
<td><img src="assets/1076580.jpg"></td>
<td><img src="assets/1068293.jpg"></td>
<td><img src="assets/1079417.jpg"></td>
</tr>
</table>

## Installation

```bash
conda create -n srarref python=3.10 -y && conda activate srarref
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Checkpoints

| checkpoint | trained on |
|---|---|
| `srarref_refcocog.pth` | RefCOCOg (umd) |
| `srarref_refcocoplus.pth` | RefCOCO+ (unc) |

Coming soon. Place the downloaded files in `checkpoints/`.

Each checkpoint contains all weights (including DINOv2 and HuBERT); only the HuBERT
configuration (`facebook/hubert-base-ls960`, `config.json`) is fetched from Hugging Face.

## Data

```
data/
  images/train2014/COCO_train2014_*.jpg                          MSCOCO train2014 images
  annotations/refcocog-umd/instances_withid.json                 RefCOCOg (umd) annotations, SeqTR/PropVG format
  annotations/refcocoplus-unc/instances_withid.json              RefCOCO+ (unc) annotations, SeqTR/PropVG format
  speech/refcocog-umd/{val,test}/*.wav                           spoken expressions (below)
  speech/refcocoplus-unc/{val,testA,testB}/*.wav
```

The annotation files are those used by [SeqTR](https://github.com/seanzhuh/SeqTR) and
[PropVG](https://github.com/Dmmm1997/PropVG). Synthesize the spoken expressions with

```bash
python tools/tts_generate.py --ann data/annotations/refcocog-umd/instances_withid.json \
    --out data/speech/refcocog-umd --splits val test --speakers en-US-GuyNeural
python tools/tts_generate.py --ann data/annotations/refcocoplus-unc/instances_withid.json \
    --out data/speech/refcocoplus-unc --splits val testA testB --speakers en-US-GuyNeural
```

## Evaluation

```bash
python tools/eval.py --ckpt checkpoints/srarref_refcocog.pth --dataset refcocog --split val
python tools/eval.py --ckpt checkpoints/srarref_refcocog.pth --dataset refcocog --split test
python tools/eval.py --ckpt checkpoints/srarref_refcocoplus.pth --dataset refcocoplus --split testA
```

Options: `--speaker` selects another synthesized voice, `--out preds.jsonl` writes the per-sample predictions.

## Visualization

```bash
python tools/eval.py --ckpt checkpoints/srarref_refcocog.pth --dataset refcocog --split val --out outputs/val.jsonl
python tools/visualize.py --pred outputs/val.jsonl --dataset refcocog --split val --n 8 --grid outputs/qualitative.jpg
```

Each panel shows the spoken expression, its waveform, the ground-truth box (green) and the prediction
(red; dashed when IoU < 0.5). `--ann-ids` selects specific samples, `--teaser out.png` draws a
speech → SRARef → box overview of the first selected sample.

## Citation

```bibtex
@article{srarref,
  title = {SRARef: Speech--image region-level alignment for referring expression comprehension},
  note  = {under review}
}
```

## License

MIT (see `LICENSE`). DINOv2, HuBERT and the RefCOCO datasets are subject to their own licenses.
