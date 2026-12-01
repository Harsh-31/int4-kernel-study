# Project website

The project page for the INT4 Kernel Study: a single static page (`index.html` +
`style.css`) with the motivation, kernels, method, results, figures and a link to the
code. No build step and no external libraries.

- `index.html`: the page
- `style.css`: styles (warm light-brown theme, phone layout)
- `assets/figures/`: the final figures, copied from
  `analysis/figures/nvidia-a100-80gb-pcie_2026-11-29T114023+0000/`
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

If the results change, re-run `python -m analysis.plots <csv>`, copy the new PNGs into
`assets/figures/`, and update the numbers in `index.html`.
