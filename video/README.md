# Explainer video (about 2 minutes)

How one word is generated through matrix multiplication, and how cuBLAS, TorchAO,
Marlin, our Triton kernel and our CUDA kernel each do that multiply. Built with
[Remotion](https://www.remotion.dev) (React → video), following the
[remotion-motion-graphics skill](https://github.com/haidrrrry/claude-remotion-skill).

Output: `out/int4_kernels_explainer.mp4` (1920×1080, 30 fps, voice + captions).

## Numbers
All latencies come from the final CARC A100 run
(`results/nvidia-a100-80gb-pcie_2026-11-29T114023+0000.csv`): mlp_up layer
(4096 → 28,672), batch 1, group size 128. TorchAO is timed as the kernel only (see the
footnote in the video and `CLAUDE.md`).

## Edit the narration
1. Edit `scripts/narration.json`. `say` is what the voice reads (spelled out for
   pronunciation, e.g. "cue-blass"); `cap` is the on-screen caption.
2. `npm run voice` regenerates the changed lines (Microsoft neural voice via `edge-tts`;
   only the narration text is sent) and rewrites `src/voice-timings.json`.
   Scene lengths follow the audio automatically.
3. `npm run render`

To try another voice, change `voice` in `narration.json` (e.g. `en-US-AvaMultilingualNeural`,
`en-US-BrianMultilingualNeural`); list voices with `.venv/bin/edge-tts --list-voices`.

## First-time setup
```bash
cd video
npm install
python3 -m venv .venv && .venv/bin/pip install edge-tts==7.4.2
npm run sfx        # synthesizes public/sfx (whoosh + music bed)
npm run studio     # live preview in the browser
npm run render     # writes out/int4_kernels_explainer.mp4
```

## Layout
- `src/scenes/` holds one file per scene: Hook, Word (how a word is made), Int4 (the memory
  bottleneck), Cublas, Torchao, Marlin, Triton, Cuda, Scores, Outro.
- `src/theme.ts` holds all colors, easings, fonts and pacing. `src/timing.ts` turns the
  voice timings into frame numbers.
