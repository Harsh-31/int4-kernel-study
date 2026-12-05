# Project website

The project page for the INT4 Kernel Study: a single static page (`index.html` +
`style.css`) with the motivation, kernels, method, results, figures and a link to the
code. No build step and no external libraries.

- `index.html`: the page
- `style.css`: styles (warm light-brown theme, phone layout)
- `assets/figures/`: the final figures, taken from the final slide deck
  (`presentation/EE-451 Project Presentation.pptx`, results slides 13–18 and backups). They use the
  full benchmark (job 14591907) plus the CUDA v2 runs (jobs 15191045 and 15254708 tuned).
  `result*.png` and `tokens_per_s.png` are the six result slides and backup B3;
  `speedup_G*`, `pct_peak_G*` and `roofline_G*` are the group-size figures, all including CUDA v2.
- `.nojekyll`: tells GitHub Pages to serve the files as they are

## View it locally

Open `docs/index.html` in a browser.

## Publish it with GitHub Pages

1. Push the repo, with this folder, to GitHub and merge it into `main`.
2. On GitHub, go to **Settings → Pages**.
3. Under "Build and deployment", choose **Deploy from a branch**, branch `main`,
   folder `/docs`, then click **Save**.
4. After a minute the site is live at `https://harsh-31.github.io/int4-kernel-study/`.

The Code button opens the repository's `main` branch.

## Updating

If the results or the deck change, replace the matching PNGs in `assets/figures/` (same file
names) and update the numbers in `index.html`.
