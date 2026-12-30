# Used by `latexmk` (and by the VS Code LaTeX Workshop extension).
# Builds main.pdf into build/ with pdfLaTeX and runs biber automatically for biblatex.
$pdf_mode = 1;
$out_dir = 'build';
$pdflatex = 'pdflatex -interaction=nonstopmode -synctex=1 %O %S';
