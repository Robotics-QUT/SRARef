"""
Synthesize speech for every referring expression of an annotation file (SeqTR/PropVG format).

Output layout (read by srarref/data.py):
    {out_root}/{split}/{ann_id}_{md5(text)[:10]}_{speaker}.wav   16 kHz mono

Example:
    python tools/tts_generate.py \
        --ann data/annotations/refcocoplus-unc/instances_withid.json \
        --out data/speech/refcocoplus-unc \
        --splits train val testA testB \
        --speakers en-US-GuyNeural en-US-JennyNeural en-GB-RyanNeural en-IN-NeerjaNeural en-AU-NatashaNeural \
        --workers 8

Requirements: pip install edge-tts soundfile ; ffmpeg on PATH.
Resume-safe: existing wav files are skipped.
"""
import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import tempfile
import time

import edge_tts

SR = 16000


def audio_name(ann_id, text, speaker):
    """Stable file name: <ann_id>_<md5(text)[:10]>_<speaker>.wav (independent of expression order)."""
    h = hashlib.md5(text.strip().lower().encode()).hexdigest()[:10]
    return f"{ann_id}_{h}_{speaker}.wav"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ann", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--splits", nargs="+", default=["train", "val", "testA", "testB"])
    p.add_argument("--speakers", nargs="+", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--rate", default="+0%", help="edge-tts speaking rate, e.g. -10%% / +10%%")
    p.add_argument("--tag", default="", help="suffix appended to the speaker in the FILE NAME (e.g. -r150 for a speed variant), "
                   "so --speaker en-US-GuyNeural-r150 selects it in tools/eval.py")
    p.add_argument("--limit", type=int, default=0, help="debug: only first N annotations per split")
    return p.parse_args()


def build_jobs(args):
    anns = json.load(open(args.ann))
    jobs, seen = [], set()
    for split in args.splits:
        items = anns[split]
        if args.limit:
            items = items[: args.limit]
        os.makedirs(os.path.join(args.out, split), exist_ok=True)
        for ann in items:
            ann_id = ann.get("id")
            for ei, expr in enumerate(ann["expressions"]):
                text = expr.strip()
                if not text:
                    continue
                for spk in args.speakers:
                    wav = os.path.join(args.out, split, audio_name(ann_id, text, spk + args.tag))
                    if not os.path.exists(wav) and wav not in seen:
                        seen.add(wav)
                        jobs.append((text, spk, wav))
    return jobs


async def synth_one(text, speaker, wav_path, rate, sem):
    async with sem:
        for attempt in range(5):
            try:
                with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                    mp3 = f.name
                await asyncio.wait_for(edge_tts.Communicate(text, speaker, rate=rate).save(mp3), timeout=30)
                subprocess.run(
                    ["ffmpeg", "-y", "-loglevel", "error", "-i", mp3, "-ar", str(SR), "-ac", "1", wav_path],
                    check=True,
                )
                os.remove(mp3)
                return True
            except Exception as e:  # network hiccups are common; retry
                await asyncio.sleep(1.5 * (attempt + 1))
                last = e
        print(f"[FAIL] {wav_path}: {last}")
        return False


async def run(jobs, rate, workers):
    sem = asyncio.Semaphore(workers)
    done, t0 = 0, time.time()
    tasks = [synth_one(t, s, w, rate, sem) for t, s, w in jobs]
    for i in range(0, len(tasks), 500):
        res = await asyncio.gather(*tasks[i : i + 500])
        done += sum(res)
        print(f"{min(i+500, len(tasks))}/{len(tasks)} ok={done} elapsed={time.time()-t0:.0f}s", flush=True)


def main():
    args = parse_args()
    jobs = build_jobs(args)
    print(f"{len(jobs)} files to synthesize")
    if jobs:
        asyncio.run(run(jobs, args.rate, args.workers))
    # manifest
    manifest = os.path.join(args.out, "manifest.json")
    json.dump({"ann": args.ann, "speakers": args.speakers, "splits": args.splits, "sr": SR}, open(manifest, "w"), indent=2)
    print("done ->", manifest)


if __name__ == "__main__":
    main()
