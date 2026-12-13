# en-zh-dub

Dub an English video into Chinese on a CPU box.

Speech recognition → faithful translation → edge-tts → fit to the cue → mix over the
original track → one MP4.

## What it does

1. **ASR** — faster-whisper (English, word timings kept).
2. **Translate** — one line per cue, faithful and complete, batched with a summary of the
   whole video as context so names stay consistent.
3. **TTS** — `edge-tts` (free, online) per cue.
4. **Fit** — the Chinese line is placed at its cue's start and given exactly the cue's
   length. Longer lines are sped up with `atempo`, capped at `--max-stretch` (1.25 by
   default); whatever still does not fit is trimmed, and the log says how many.
5. **Mux** — the original track is ducked under the dub with `sidechaincompress`, then
   mixed and remuxed with the untouched video stream.

Nothing drifts: every line starts where its English original started.

## Use

```bash
pip install -r requirements.txt

export OPENAI_BASE_URL=http://127.0.0.1:4000/v1   # any OpenAI-compatible endpoint
export OPENAI_API_KEY=...
export OPENAI_MODEL=deepseek-flash
export HF_ENDPOINT=https://hf-mirror.com          # only if huggingface.co is blocked

python dub.py --video src/yt.mp4 --out out
```

Output: `out/dubbed.mp4`, `out/dub.wav`, `out/dub.json` (per-cue translation, measured
duration, atempo, trimmed seconds).

Useful flags: `--limit N` (first N cues only), `--no-mux` (stop after the audio track),
`--voice`, `--max-stretch`, `--duck-db`, `--jobs`, `--transcript existing.json`.

## Contracts

- **In:** any video ffmpeg can read, or a `transcript.json` produced by
  [cn-video-captions](https://github.com/kino6052/cn-video-captions) (`[{n, start, end, en}]`).
- **Out:** `dub.json` with `{n, start, end, en, zh, dub{dur, slot, atempo, kept, trimmed}}`.

The two projects are separate repos. This one owns translation, synthesis, fitting and
muxing; it does not own the transcript format — it reads it.

## Test the result, don't assume it

`probe_lang.py` asks whisper per window which language best explains the audio, and
compares the confidence of the same window forced to `zh` and to `en`:

```bash
python probe_lang.py out/dubbed.mp4 --windows 3
# verdict: 3/3 windows are best explained as Chinese -> CHINESE DOMINANT
```

Run it on every dub. A mix can contain a perfectly good Chinese track and still be
English-dominant, because whisper labels only one language per window.

## Known limits

- Single voice for every speaker (no diarisation).
- The original is only ducked, never removed — a faint English remains underneath.
- Lines longer than `slot * max_stretch` lose their tail; watch the logged count.
- `edge-tts` needs network access at render time.
