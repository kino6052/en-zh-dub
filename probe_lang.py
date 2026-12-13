#!/usr/bin/env python3
"""Is the sound in this file Chinese? Ask whisper, per window, and print a verdict.

Whisper labels one language per window, so a mixed track can be reported as English
while Chinese is underneath. This prints, for several windows: the detected language,
its probability, and the confidence of the same audio forced to zh and to en. A mixed
track shows zh probability near 0 in detection but high confidence when forced to zh.

    python probe_lang.py dubbed.mp4 [--track 1] [--windows 5]
"""

import argparse
import subprocess
import sys
import tempfile
import os

import numpy as np


def windows(path, track=0, count=5, secs=15):
    total = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                  "-of", "default=nw=1:nk=1", path],
                                 capture_output=True, text=True, check=True).stdout)
    step = max(secs, total / (count + 1))
    return [min(total - secs, i * step) for i in range(1, count + 1)], int(total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--track", type=int, default=0, help="audio stream index")
    ap.add_argument("--windows", type=int, default=5)
    ap.add_argument("--secs", type=int, default=15)
    args = ap.parse_args()

    from faster_whisper import WhisperModel
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    model = WhisperModel("small", device="cpu", compute_type="int8")

    starts, total = windows(args.file, args.track, args.windows, args.secs)
    print(f"{args.file} (track {args.track}), {total:.0f}s, {len(starts)} windows\n")
    verdicts = []
    for t in starts:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav = tmp.name
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t), "-t", str(args.secs),
                        "-i", args.file, "-map", f"0:a:{args.track}", "-ac", "1", "-ar", "16000",
                        wav], check=True)
        import wave
        with wave.open(wav, "rb") as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        audio = pcm.astype(np.float32) / 32768.0
        os.unlink(wav)

        lang, prob, _ = model.detect_language(audio)
        forced = {}
        for code in ("zh", "en"):
            segs, _ = model.transcribe(audio, language=code, beam_size=1, vad_filter=True)
            segs = list(segs)
            if segs:
                text = "".join(s.text for s in segs).strip()
                lp = sum(s.avg_logprob for s in segs) / len(segs)
            else:
                text, lp = "", -5.0
            forced[code] = (lp, text[:60])
        win = max(forced, key=lambda c: forced[c][0])
        verdicts.append(win)
        print(f"t={t:6.1f}s  detected={lang}({prob:.2f})  forced zh lp={forced['zh'][0]:+.2f} "
              f"en lp={forced['en'][0]:+.2f}  -> {win}")
        print(f"          zh: {forced['zh'][1]}")
        print(f"          en: {forced['en'][1]}")
    zh = verdicts.count("zh")
    print(f"\nverdict: {zh}/{len(verdicts)} windows are best explained as Chinese"
          f" -> {'CHINESE DOMINANT' if zh * 2 > len(verdicts) else 'ENGLISH DOMINANT'}")


if __name__ == "__main__":
    sys.exit(main())
