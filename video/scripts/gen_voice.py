"""Generate the voice-over: one MP3 per narration line, plus a timing file.

Uses edge-tts (Microsoft neural voices). Only the narration text is sent.
Output:
  public/voice/<scene>_<i>.mp3
  src/voice-timings.json  -> {voice, scenes: [{id, lines: [{file, sec, cap}]}]}
The video reads the timing file, so scene lengths always match the audio.
Run from video/:  .venv/bin/python scripts/gen_voice.py
"""
import asyncio
import json
import subprocess
from pathlib import Path

import edge_tts

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "narration.json"
OUT_DIR = ROOT / "public" / "voice"
TIMINGS = ROOT / "src" / "voice-timings.json"


def duration_sec(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def trim_silence(src: Path, dst: Path) -> None:
    """Cut the silence the service leaves at both ends; the video adds its own pauses."""
    trim = "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.03"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af",
         f"{trim},areverse,{trim},areverse", "-b:a", "128k", str(dst)],
        check=True)


async def main() -> None:
    spec = json.loads(SCRIPT.read_text())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result = {"voice": spec["voice"], "scenes": []}
    for scene in spec["scenes"]:
        lines = []
        for i, line in enumerate(scene["lines"]):
            name = f"{scene['id']}_{i}.mp3"
            path = OUT_DIR / name
            # Cache: skip lines whose text, voice and rate have not changed.
            key = f"trim1|{spec['voice']}|{spec['rate']}|{line['say']}"
            stamp = path.with_suffix(".txt")
            if not (path.exists() and stamp.exists() and stamp.read_text() == key):
                for attempt in range(5):  # the free service drops connections now and then
                    try:
                        tts = edge_tts.Communicate(line["say"], spec["voice"], rate=spec["rate"])
                        raw = path.with_suffix(".raw.mp3")
                        await tts.save(str(raw))
                        trim_silence(raw, path)
                        raw.unlink()
                        break
                    except edge_tts.exceptions.EdgeTTSException:
                        if attempt == 4:
                            raise
                        await asyncio.sleep(3 * (attempt + 1))
                stamp.write_text(key)
            lines.append({"file": f"voice/{name}", "sec": round(duration_sec(path), 3),
                          "cap": line["cap"], "say": line["say"]})
        result["scenes"].append({"id": scene["id"], "lines": lines})
        total = sum(l["sec"] for l in lines)
        print(f"{scene['id']:8s} {len(lines)} lines  {total:5.1f}s")
    TIMINGS.write_text(json.dumps(result, indent=2))
    grand = sum(l["sec"] for s in result["scenes"] for l in s["lines"])
    print(f"speech total {grand:.1f}s")


if __name__ == "__main__":
    asyncio.run(main())
