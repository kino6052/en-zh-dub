#!/usr/bin/env python3
"""Dub an English video into Chinese.

Speech recognition -> faithful translation -> edge-tts -> fit to the cue ->
mix over the (ducked) original track -> one MP4.

The fitting rule is deliberate: a Chinese line that is longer than its slot is
sped up with atempo, capped at --max-stretch; whatever still does not fit is
trimmed and logged. Nothing ever drifts out of sync with the picture.
"""

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed

RATE = 24000
DEFAULTS = {"voice": "zh-CN-YunxiNeural", "max_stretch": 1.25, "batch": 80,
            "rate": "+12%", "threads": 4, "jobs": 12}  # Chinese runs longer than English; start a bit faster


T0 = __import__("time").time()


def log(msg):
    print(f"[{__import__('time').time() - T0:6.1f}s] {msg}", flush=True)


# ------------------------------------------------------------------ audio in
def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", path], capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def wav16k(path, out):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-ac", "1",
                    "-ar", "16000", "-c:a", "pcm_s16le", out], check=True)
    return out


def load_wav(path):
    import numpy as np
    with wave.open(path, "rb") as w:
        assert w.getframerate() == RATE, f"{path} is {w.getframerate()} Hz, expected {RATE}"
        pcm = w.readframes(w.getnframes())
    return np.frombuffer(pcm, dtype="<i2")


def write_wav(path, samples):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(samples.astype("<i2").tobytes())
    return path


# ------------------------------------------------------------------ A: asr
def transcribe(video, workdir, model_name="small", threads=DEFAULTS["threads"], words=False):
    """English speech -> [{n, start, end, en}]. Word timings only when asked for:
    the dub never reads them and they cost a second ASR pass."""
    from faster_whisper import WhisperModel
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    import numpy as np
    wav = wav16k(video, os.path.join(workdir, "src16k.wav"))
    # hand whisper an array, not a path: this PyAV build rejects faster-whisper's av.open call
    with wave.open(wav, "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=threads)
    segments, _ = model.transcribe(pcm.astype(np.float32) / 32768.0, language="en",
                                   beam_size=5, vad_filter=True, word_timestamps=words)
    cues = []
    for i, s in enumerate(segments, 1):
        text = s.text.strip()
        if not text:
            continue
        cue = {"n": i, "start": round(s.start, 3), "end": round(s.end, 3), "en": text}
        if words:
            cue["words"] = [{"w": w.word, "s": round(w.start, 3), "e": round(w.end, 3),
                             "p": round(w.probability, 3)} for w in (s.words or [])]
        cues.append(cue)
    log(f"A asr: {len(cues)} cues from {probe(video):.0f}s")
    return cues


# ------------------------------------------------------------------ B: translate
class Translator:
    """OpenAI-compatible endpoint. Disabled (and the run fails loudly) without one."""

    def __init__(self, base=None, model=None, key=None):
        self.base = (base or os.environ.get("OPENAI_BASE_URL") or "").rstrip("/")
        self.key = key or os.environ.get("OPENAI_API_KEY") or ""
        self.model = model or os.environ.get("OPENAI_MODEL") or "gpt-4o-mini"
        self.on = bool(self.base and self.key)

    def ask(self, prompt, timeout=180):
        body = json.dumps({"model": self.model, "temperature": 0,
                           "messages": [{"role": "user", "content": prompt}],
                           "reasoning_effort": "none"}).encode()
        req = urllib.request.Request(f"{self.base}/chat/completions", data=body,
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            msg = json.loads(resp.read())["choices"][0]["message"]
        return msg.get("content") or msg.get("reasoning_content") or ""


def parse_json(text):
    raw = re.sub(r"```(?:json)?|```", "", text or "").strip()
    m = re.search(r"[\[{].*[\]}]", raw, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def context_of(cues, tr, sample_n=40):
    step = max(1, len(cues) // sample_n)
    sample = "\n".join(c["en"] for c in cues[::step][:sample_n])
    return tr.ask("Here is a sample of an English video's transcript:\n" + sample +
                  "\n\nIn 3 sentences: what is the video about, who is speaking, and any "
                  "proper nouns (people, companies, products) that must be translated "
                  "consistently. Output only those sentences.", timeout=120).strip()


def translate_batch(batch, ctx, tr):
    lines = "\n".join(f"{c['n']}|{c['en']}" for c in batch)
    out = tr.ask(
        "Context:\n" + ctx + "\n\n"
        "Translate these English subtitle lines into spoken Chinese, faithfully and completely.\n"
        "Rules: keep every piece of information; do not add, explain or summarise; keep it "
        "speakable aloud in one breath; keep proper nouns in their usual Chinese form, leaving "
        "brands that Chinese audiences say in English in English (OpenAI, GPT).\n"
        "Format: JSON array [{\"n\": line number, \"zh\": translation}].\n\n" + lines)
    data = parse_json(out)
    return data if isinstance(data, list) else []


def stage_translate(cues, ctx, tr, jobs=4, batch=DEFAULTS["batch"]):
    batches = [cues[i:i + batch] for i in range(0, len(cues), batch)]
    log(f"B translate: {len(batches)} batches of {batch}")

    def work(b):
        for attempt in (1, 2):
            try:
                got = translate_batch(b, ctx, tr)
                if got:
                    return {str(x.get("n")): str(x.get("zh", "")).strip() for x in got}
            except Exception as e:
                log(f"B batch retry {attempt}: {type(e).__name__}")
        return {}

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        parts = list(pool.map(work, batches))
    by_n = {}
    for p in parts:
        by_n.update(p)
    missing = 0
    for c in cues:
        zh = by_n.get(str(c["n"]), "") or c.get("zh") or ""  # keep an earlier translation
        c["zh"] = zh
        if not zh:
            missing += 1
    log(f"B translate: {len(cues) - missing}/{len(cues)} translated, {missing} empty")
    return cues


# ------------------------------------------------------------------ C: tts + fit
async def _say(text, voice, path, rate="+0%"):
    import edge_tts
    await edge_tts.Communicate(text, voice, rate=rate).save(path)


def tts_cue(cue, voice, workdir, rate=DEFAULTS["rate"]):
    mp3 = os.path.join(workdir, f"c{cue['n']:05d}.mp3")
    if not os.path.exists(mp3) or os.path.getsize(mp3) < 1000:
        asyncio.run(_say(cue["zh"], voice, mp3, rate))
    return mp3, probe(mp3)


def fit_cue(cue, mp3, dur, max_stretch, workdir):
    """Return a wav of exactly the cue's length, sped up if needed, trimmed if desperate."""
    slot = max(0.2, cue["end"] - cue["start"])
    atempo = 1.0
    if dur > slot:
        atempo = min(dur / slot, max_stretch)
    out = os.path.join(workdir, f"f{cue['n']:05d}.wav")
    filters = [f"atempo={atempo:.4f}"] if atempo > 1.001 else []
    filters += [f"aresample={RATE}", "aformat=sample_fmts=s16:channel_layouts=mono"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", mp3, "-t", f"{slot:.3f}",
                    "-af", ",".join(filters) if filters else "anull",
                    "-ar", str(RATE), "-ac", "1", "-c:a", "pcm_s16le", out], check=True)
    fitted = probe(out)
    return out, {"dur": round(dur, 3), "slot": round(slot, 3), "atempo": round(atempo, 3),
                 "kept": round(fitted, 3), "trimmed": round(max(0.0, dur / max(atempo, 1e-6) - slot), 3)}


def stage_dub(cues, voice, max_stretch, workdir, jobs=4, limit=0, rate=DEFAULTS["rate"]):
    work = [c for c in cues if c.get("zh")]
    if limit:
        work = work[:limit]
    log(f"C tts: {len(work)} cues with {voice}")

    def work_one(c):
        try:
            mp3, dur = tts_cue(c, voice, workdir, rate)
            wav, meta = fit_cue(c, mp3, dur, max_stretch, workdir)
            return c["n"], wav, meta
        except Exception as e:
            log(f"C cue {c['n']} failed: {type(e).__name__}")
            return c["n"], None, None

    done = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(work_one, c) for c in work]
        for i, fut in enumerate(as_completed(futures), 1):
            done.append(fut.result())
            if i % 10 == 0 or i == len(work):
                log(f"C tts: {i}/{len(work)} cues")
    by_n = {c["n"]: c for c in cues}
    for n, wav, meta in done:
        if wav:
            by_n[n]["dub"] = {"wav": wav, **meta}
    stretched = sum(1 for c in cues if c.get("dub", {}).get("atempo", 1) > 1.001)
    clipped = sum(1 for c in cues if c.get("dub", {}).get("trimmed", 0) > 0.05)
    log(f"C tts: {sum(1 for c in cues if c.get('dub'))} rendered, "
        f"{stretched} stretched, {clipped} still too long after the cap")
    return cues


# ------------------------------------------------------------------ D: assemble
def build_track(cues, video_dur, out_wav):
    """Lay every fitted cue at its start time on a silent timeline."""
    import numpy as np
    total = int(video_dur * RATE) + RATE
    track = np.zeros(total, dtype=np.int32)
    placed = 0
    for c in cues:
        d = c.get("dub")
        if not d:
            continue
        samples = load_wav(d["wav"]).astype(np.int32)
        at = int(c["start"] * RATE)
        end = min(total, at + len(samples))
        track[at:end] += samples[:end - at]
        placed += 1
    # edge-tts lands around -7 dBFS, so the dub sat well under the original narration
    # and sounded missing. Normalise the whole bed, up or down, to a fixed headroom.
    peak = max(1, int(abs(track).max()))
    track = track * (0.55 * 32767 / peak)
    write_wav(out_wav, track.clip(-32768, 32767).astype("<i2"))
    # peak normalisation is not loudness: edge-tts speech sits near -20 LUFS, which sounds
    # quiet next to a normal video track, so measure it with EBU R128 and fix it once.
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", out_wav,
                    "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", str(RATE),
                    "-ac", "1", "-c:a", "pcm_s16le", out_wav + ".norm.wav"], check=True)
    os.replace(out_wav + ".norm.wav", out_wav)
    log(f"D track: {placed} cues on a {video_dur:.0f}s timeline -> {out_wav}")
    return out_wav


def build_track_ffmpeg(cues, video_dur, out_wav):
    """Same timeline, built by ffmpeg instead of numpy: one adelay per cue, one amix.

    Faster to reason about and it streams; the graph gets long, so cues are mixed in
    groups of 64 and the group mixes are mixed again.
    """
    placed = [c for c in cues if c.get("dub")]
    groups = [placed[i:i + 64] for i in range(0, len(placed), 64)]
    parts = []
    for gi, group in enumerate(groups):
        args, graph, labels = [], [], []
        for k, c in enumerate(group):
            args += ["-i", c["dub"]["wav"]]
            ms = int(c["start"] * 1000)
            graph.append(f"[{k}:a]aresample={RATE},aformat=sample_fmts=s16:channel_layouts=mono,"
                         f"adelay={ms}:all=1[c{k}]")
            labels.append(f"[c{k}]")
        graph.append(f"{''.join(labels)}amix=inputs={len(group)}:duration=longest:"
                     f"normalize=0,apad=whole_dur={video_dur:.3f}[g{gi}]")
        part = os.path.join(os.path.dirname(out_wav), f"part{gi}.wav")
        subprocess.run(["ffmpeg", "-v", "error", "-y", *args,
                        "-filter_complex", ";".join(graph), "-map", f"[g{gi}]",
                        "-ar", str(RATE), "-ac", "1", "-c:a", "pcm_s16le", part], check=True)
        parts.append(part)
    if len(parts) == 1:
        os.replace(parts[0], out_wav)
    else:
        args, graph, labels = [], [], []
        for k, part in enumerate(parts):
            args += ["-i", part]
            labels.append(f"[{k}:a]")
        graph.append(f"{''.join(labels)}amix=inputs={len(parts)}:duration=longest:normalize=0[m]")
        subprocess.run(["ffmpeg", "-v", "error", "-y", *args, "-filter_complex", ";".join(graph),
                        "-map", "[m]", "-ar", str(RATE), "-ac", "1", "-c:a", "pcm_s16le",
                        out_wav], check=True)
        for part in parts:
            os.remove(part)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", out_wav,
                    "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", str(RATE),
                    "-ac", "1", "-c:a", "pcm_s16le", out_wav + ".norm.wav"], check=True)
    os.replace(out_wav + ".norm.wav", out_wav)
    log(f"D track: {len(placed)} cues in {len(groups)} ffmpeg mix(es) -> {out_wav}")
    return out_wav


def mux(video, dub_wav, out_mp4, duck_db, mode="replace"):
    """Replace the original audio, or (mode="duck") duck it under the dub and mix."""
    if mode in ("replace", "both"):
        args = ["ffmpeg", "-v", "error", "-y", "-i", video, "-i", dub_wav,
                "-map", "0:v", "-map", "1:a"]
        if mode == "both":  # keep the English as a second, selectable track
            args += ["-map", "0:a"]
        subprocess.run(args + ["-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
                               "-ar", "48000", "-ac", "2",
                               "-metadata:s:a:0", "title=中文配音",
                               "-metadata:s:a:0", "language=zho",
                               "-disposition:a:0", "default"]
                       + (["-metadata:s:a:1", "title=original",
                           "-metadata:s:a:1", "language=eng",
                           "-disposition:a:1", "0"] if mode == "both" else [])
                       + [out_mp4], check=True)
        log(f"D mux: {out_mp4} ({'Chinese default + original track' if mode == 'both' else 'original audio dropped'})")
        return
    # Background + voice: the dub keys a compressor on the original, so the music and
    # room tone stay audible between lines and drop out of the way under the Chinese.
    # The dub feeds two filters (the sidechain and the mixer), so it MUST be split:
    # a filter output can only be consumed once, and reusing the label silently produced
    # an English-only mix. Everything here is measured, not assumed.
    graph = ("[0:a]aresample=48000[orig];"
             "[1:a]aresample=48000,volume=2.0,asplit=2[d1][d2];"
             "[orig][d1]sidechaincompress=threshold=0.005:ratio=20:attack=5:release=250[bg];"
             "[bg][d2]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[mix]")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-i", dub_wav,
                    "-filter_complex", graph, "-map", "0:v", "-map", "[mix]",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-ac", "2",
                    "-metadata:s:a:0", "language=zho", "-metadata:s:a:0", "title=中文配音+原声",
                    out_mp4], check=True)
    log(f"D mux: {out_mp4}")


def write_english(cues, outdir):
    """Plain English transcript: timed SRT, plain text, and the cue JSON the rest reuses."""
    def ts(t):
        return f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{t % 60:06.3f}".replace(".", ",")

    srt = "\n".join(f"{c['n']}\n{ts(c['start'])} --> {ts(c['end'])}\n{c['en']}\n"
                     for c in cues if c.get("en"))
    txt = "\n".join(c["en"] for c in cues if c.get("en"))
    open(os.path.join(outdir, "transcript.srt"), "w", encoding="utf-8").write(srt)
    open(os.path.join(outdir, "transcript.txt"), "w", encoding="utf-8").write(txt + "\n")
    json.dump({"cues": cues}, open(os.path.join(outdir, "transcript.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    log(f"A transcript: {len(cues)} cues, {sum(len(c['en'].split()) for c in cues)} words -> transcript.srt/.txt")


def write_triple(cues, path):
    """The three parallel texts: Chinese, pinyin, English — one SRT, three lines per cue."""
    from pypinyin import pinyin, Style

    def ts(t):
        return f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{t % 60:06.3f}".replace(".", ",")

    blocks = []
    for c in cues:
        if not c.get("zh"):
            continue
        py = " ".join(x[0] for x in pinyin(c["zh"], style=Style.TONE))
        blocks.append(f"{c['n']}\n{ts(c['start'])} --> {ts(c['end'])}\n{c['zh']}\n{py}\n{c['en']}\n")
    open(path, "w", encoding="utf-8").write("\n".join(blocks))
    log(f"D subs: {len(blocks)} cues -> {path}")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--voice", default=DEFAULTS["voice"])
    ap.add_argument("--max-stretch", type=float, default=DEFAULTS["max_stretch"],
                    help="cap on atempo; longer lines are trimmed instead")
    ap.add_argument("--duck-db", type=float, default=-15, help="how much the original drops")
    ap.add_argument("--mixer", choices=("ffmpeg", "numpy"), default="ffmpeg")
    ap.add_argument("--mode", choices=("duck", "both", "replace"), default="duck",
                    help="both: Chinese default + original track; replace: Chinese only; duck: mix")
    ap.add_argument("--rate", default=DEFAULTS["rate"], help="edge-tts speaking rate, e.g. +12%%")
    ap.add_argument("--jobs", type=int, default=DEFAULTS["jobs"],
                    help="parallel translation batches and TTS calls")
    ap.add_argument("--threads", type=int, default=DEFAULTS["threads"], help="whisper threads")
    ap.add_argument("--words", action="store_true", help="keep word timings in the transcript")
    ap.add_argument("--limit", type=int, default=0, help="first N cues only (testing)")
    ap.add_argument("--transcript", help="reuse an existing transcript json instead of ASR")
    ap.add_argument("--model", default="small", help="whisper model for English ASR")
    ap.add_argument("--no-mux", action="store_true")
    ap.add_argument("--asr-only", action="store_true",
                    help="stop after ASR: write transcript.srt/.txt/.json, no translation or TTS")
    ap.add_argument("--remix", action="store_true",
                    help="skip translate and tts, reuse dub.json cue audio (fast iteration on levels)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    work = os.path.join(args.out, "work")
    os.makedirs(work, exist_ok=True)
    tr = Translator()
    if not tr.on and not (args.remix or args.asr_only):
        sys.exit("no LLM endpoint: set OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL")

    if args.transcript:
        cues = json.load(open(args.transcript, encoding="utf-8"))
        cues = cues["cues"] if isinstance(cues, dict) else cues
        log(f"A asr: reused {len(cues)} cues from {args.transcript}")
    else:
        cues = transcribe(args.video, work, args.model, args.threads, args.words)
    if args.limit:
        cues = cues[:args.limit]

    if args.asr_only:
        write_english(cues, args.out)
        return
    if args.remix:
        for c in cues:
            c["dub"] = {"wav": c["dub"]["wav"]} if c.get("dub") else {}
        log(f"C tts: --remix, reusing {sum(1 for c in cues if c.get('dub'))} fitted cues")
    else:
        ctx_path = os.path.join(args.out, "context.txt")
    if os.path.exists(ctx_path) and os.path.getsize(ctx_path) > 20:
        ctx = open(ctx_path, encoding="utf-8").read()
        log("B context: cached")
    else:
        ctx = context_of(cues, tr)
        open(ctx_path, "w", encoding="utf-8").write(ctx)
        log("B context: " + " ".join(ctx.split())[:160])
        cues = stage_translate(cues, ctx, tr, jobs=args.jobs)
        cues = stage_dub(cues, args.voice, args.max_stretch, work, jobs=args.jobs, rate=args.rate)

    dur = probe(args.video)
    build = build_track_ffmpeg if args.mixer == "ffmpeg" else build_track
    dub_wav = build(cues, dur, os.path.join(args.out, "dub.wav"))
    json.dump({"cues": cues, "voice": args.voice, "max_stretch": args.max_stretch},
              open(os.path.join(args.out, "dub.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    write_triple(cues, os.path.join(args.out, "triple.srt"))
    if not args.no_mux:
        mux(args.video, dub_wav, os.path.join(args.out, "dubbed.mp4"), args.duck_db,
            args.mode)


if __name__ == "__main__":
    main()
