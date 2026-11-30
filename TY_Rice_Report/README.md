# Project report: Rice Crop-Failure Early Warning (LaTeX)

Follows the college report format: A4, Times, 12 pt justified, 1.5 spacing, margins left 1.5 in / others 1 in,
chapter heads 16 pt caps, IEEE references in order of first citation, Roman then Arabic page numbers,
header = project title (10 pt, right), footer = "Dept. of Computer Engineering, MITAOE" (10 pt, left) + page number (centre).

## Compile
Upload the whole folder to Overleaf (main file `main.tex`, compiler pdfLaTeX), or locally:
`pdflatex main.tex` twice (the second run builds the contents and lists).
The font is `mathptmx` (Times-compatible). For the exact "Times New Roman" file use XeLaTeX and the two lines noted at the top of `main.tex`.

## Page limit (max 50) and tables
Tables are black and white (headers are bold only; no cell colours). Page count could not be checked here because LaTeX was not available,
so this is an estimate: chapters 1-7 about 36 pages, with references about 38, with front pages about 48.
If your compiled PDF is over 50 pages, trim in this order (each saves roughly half a page or more):
1. `c6_results.tex`: remove the `home.png` screenshot, then the `tab:speed` table.
2. `c5_impl.tex`: remove the `tab:mod` module table or the code listing.
3. `c4_design.tex`: remove the block diagram (`fig:block`).
4. `c2_survey.tex`: remove the "Critical Analysis" section.
Check the contents page too: it lists chapters and sections only (`\setcounter{tocdepth}{1}` in `main.tex`).

## Fill in before submission (top of `main.tex`)
Guide, HOD and the three PRNs are filled in. Still open: `\AcademicYear` and `\SubmitDate`.
Then: team contributions are not required by this format; add the live-app address in Appendix A,
the plagiarism report in Appendix D, and confirm the cover and certificate against the college template.

## Folders
- `chapters/`  front pages (`p0`..`p5`), chapters `c1`..`c7`, `refs.tex`, `appendices.tex`; `chapters/parts/` are shared sections
- `figures/`   charts made from the project data by `code/make_figures.py`
- `screens/`   real screenshots of the running application
- `code/`      `make_figures.py` (figures), `gen_refs.py` (IEEE reference order), `cv_measured.json` and `models_measured.json` (measured on the live app)
