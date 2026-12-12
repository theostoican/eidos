# Paper

"Diversity Rewards Do Not Make Test-Time Voting Pay Off in a Vision-Language Model" (workshop draft, anonymous
for double-blind review; the layout is a plain `article` until the workshop's style file is known).

- `main.tex`, `refs.bib`: the paper. Figures are pgfplots drawn from `data/*.dat`, so there are no image files.
- `main.pdf`: the latest build.
- `figdata.py`: regenerates `data/` (Figure 2 curves and `data/numbers.md`, every number the main-recipe figures use)
  from `../remote/results` and `../remote/runs`, plain `python3`. `RECIPE=orig python3 figdata.py` writes
  `data/numbers_orig.md` for the smaller recipe (Appendix D). `../analysis/fig2_untrained.py` writes
  `data/fig2_baseVerl.dat`, the untrained curve in Figure 2.
- Table 1 comes from `../analysis/unified.py`; the verl section and appendix from `../analysis/runverl.py`; the
  longer-training appendix from `../analysis/run150.py`.
- Build: `tectonic main.tex`, or `latexmk -pdf main.tex`, or upload `main.tex`, `refs.bib` and `data/` to Overleaf
  (pdfLaTeX, TeX Live 2024 or later).
- `../remote/` (the synced run outputs) is not in the repository, so the scripts need it copied in to regenerate the
  numbers.
