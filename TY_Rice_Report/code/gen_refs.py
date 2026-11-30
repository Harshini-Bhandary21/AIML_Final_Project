"""Builds chapters/refs.tex with the references in order of first citation (IEEE style)."""
import re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
REFS = {
 "pmfby": r"Government of India, Ministry of Agriculture and Farmers Welfare, ``Pradhan Mantri Fasal Bima Yojana (PMFBY).'' [Online]. Available: \url{https://pmfby.gov.in}. [Accessed: Nov. 29, 2026].",
 "thulasi2026": r"Thulasi \emph{et al.}, ``Machine learning framework for crop yield prediction under climate variability,'' in \emph{Proc. IEEE ETAACT}, 2026, doi: 10.1109/ETAACT69135.2026.11541517.",
 "augustin2025": r"Augustin, Gopinath, Karali and Rao, ``Machine-learning crop-yield modelling with climate, soil and remote-sensing features,'' \emph{IEEE Access}, vol. 13, pp. 70018--70043, 2025, doi: 10.1109/ACCESS.2025.3562397.",
 "liu2026": r"Liu \emph{et al.}, ``County-level rice yield estimation with meteorology, remote sensing and soil,'' \emph{IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens.}, vol. 19, pp. 13959--13972, 2026, doi: 10.1109/JSTARS.2026.3680496.",
 "zou2026": r"Zou, Mao, Meng, Bateni and Shi, ``Phase-informed cross-variable transformer for county-level corn yield estimation,'' \emph{IEEE Geosci. Remote Sens. Lett.}, vol. 23, art. 2508605, 2026, doi: 10.1109/LGRS.2026.3743156.",
 "gu2025": r"Gu \emph{et al.}, ``SPEI drought and crop loss,'' \emph{IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens.}, 2025, doi: 10.1109/JSTARS.2025.3572312.",
 "spei": r"S. M. Vicente-Serrano, S. Beguer\'ia and J. I. L\'opez-Moreno, ``A multiscalar drought index sensitive to global warming: The standardized precipitation evapotranspiration index,'' \emph{J. Climate}, vol. 23, no. 7, 2010.",
 "breiman": r"L. Breiman, ``Random forests,'' \emph{Mach. Learn.}, vol. 45, no. 1, pp. 5--32, 2001.",
 "shap": r"S. M. Lundberg and S.-I. Lee, ``A unified approach to interpreting model predictions,'' in \emph{Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)}, 2017.",
 "kapoor2023": r"S. Kapoor and A. Narayanan, ``Leakage and the reproducibility crisis in machine-learning-based science,'' \emph{Patterns}, vol. 4, no. 9, art. 100804, 2023, doi: 10.1016/j.patter.2023.100804.",
 "grinsztajn2022": r"L. Grinsztajn, E. Oyallon and G. Varoquaux, ``Why do tree-based models still outperform deep learning on typical tabular data?,'' in \emph{Proc. NeurIPS Datasets and Benchmarks Track}, 2022, arXiv:2207.08815.",
 "icrisat": r"ICRISAT, ``District Level Database (Mendeley Data copy),'' doi: 10.17632/ywp3y5j9vv.1. [Online]. Available: \url{https://doi.org/10.17632/ywp3y5j9vv.1}. [Accessed: Nov. 29, 2026].",
 "apy": r"Directorate of Economics and Statistics, Government of India, ``Crop-wise area, production and yield,'' via India Data Portal. [Online]. Available: \url{https://data.gov.in}. [Accessed: Nov. 29, 2026].",
 "imd": r"India Meteorological Department, Pune, ``Gridded rainfall and temperature data.'' [Online]. Available: \url{https://imdpune.gov.in}. [Accessed: Nov. 29, 2026].",
 "geob": r"geoBoundaries, ``India ADM1 and ADM2 boundaries (ODbL 1.0).'' [Online]. Available: \url{https://www.geoboundaries.org}. [Accessed: Nov. 29, 2026].",
 "sklearn": r"F. Pedregosa \emph{et al.}, ``Scikit-learn: Machine learning in Python,'' \emph{J. Mach. Learn. Res.}, vol. 12, pp. 2825--2830, 2011.",
 "fastapi": r"S. Ram\'irez, ``FastAPI documentation.'' [Online]. Available: \url{https://fastapi.tiangolo.com}. [Accessed: Nov. 29, 2026].",
}
def expand(path, seen=None):
    t = path.read_text(encoding="utf8")
    def sub(m):
        p = ROOT / (m.group(1) + ".tex")
        return expand(p) if p.exists() else ""
    return re.sub(r"\\input\{([^}]*)\}", sub, t)
main = ""
for n in ["c1_intro", "c2_survey", "c3_req", "c4_design", "c5_impl", "c6_results", "c7_conclusion"]:
    main += expand(ROOT / "chapters" / (n + ".tex")) + "\n"
order = []
for m in re.findall(r"\\cite\{([^}]*)\}", main):
    for k in m.split(","):
        k = k.strip()
        if k not in order:
            order.append(k)
missing = [k for k in order if k not in REFS]
assert not missing, missing
unused = [k for k in REFS if k not in order]
lines = ["\\begin{thebibliography}{99}", "\\addcontentsline{toc}{chapter}{References}"]
lines += [f"\\bibitem{{{k}}} {REFS[k]}" for k in order]
lines.append("\\end{thebibliography}\n")
(ROOT / "chapters" / "refs.tex").write_text("\n".join(lines), encoding="utf8")
print("references:", len(order), "order:", order, "unused:", unused)
