# Final report (LaTeX)

This report follows the MLSys 2025 LaTeX template supplied in `report.zip`. The template style and bibliography files are copied into this folder unchanged. The earlier Phase 1 draft remains under `../phase1/`.

## Build

From this directory, use Tectonic or a LaTeX installation with BibTeX:

```bash
python3 make_figures.py
tectonic main.tex
```

The figure script uses only Python's standard library. It creates SVG previews and vector PDF figures for LaTeX. The main document assembles the required sections and places the Appendix after the Conclusion, followed by References.

The report combines earlier group B8-E and segmented-graph pilot evidence with our FP16 full evaluation. The experiment setups and claims are kept separate in the text and tables.

The report uses the MLSys final mode to suppress the PDF's review ruler. The Appendix uses full-width tables placed directly after their explanations. The included `.vscode/settings.json` hides editor gutter line numbers for this report folder.
