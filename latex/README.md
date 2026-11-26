# LaTeX report

`report.tex` is the editable source for the current assignment report. Its cover,
Latin Modern typography, 22 mm margins, colors, running headers, and numbered
sections reproduce the style of the student's previous report PDF.

Build from the repository root with `make -C latex`. The build uses pdfLaTeX,
standard TeX Live packages, and the existing figures in `results/figures/`.
It writes the final PDF to `Reports/Sajjad_Ranjbar_Yazdi_405522012.pdf`.
Intermediate files stay in `latex/.build/`.
