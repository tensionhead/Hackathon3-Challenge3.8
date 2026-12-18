"""Result tables for drf_basics.tex, from the JSON files of coherence_study.py and lowkv_temview.py.

    python known_knob_alignment/studies/coherence_lowkv/make_student_tables.py
"""
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def coherence_table(path, out, label_map=None):
    if not path.exists():
        out.write_text("\\emph{(results pending)}\n")
        return
    R = json.loads(path.read_text())
    conds = list(dict.fromkeys(r["cond"] for r in R))
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             " & \\multicolumn{2}{c}{plain} & \\multicolumn{2}{c}{robust} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
             "condition & scores & $E$ (mean) & scores & $E$ (mean) \\\\", "\\midrule"]
    for c in conds:
        row = [(label_map or {}).get(c, c)]
        for v in ("plain", "robust"):
            rr = [r for r in R if r["cond"] == c and r["variant"] == v]
            if not rr:
                row += ["--", "--"]
                continue
            row += [", ".join(str(r["score"]) for r in rr), f"{statistics.mean(r['E'] for r in rr):.2f}"]
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    out.write_text("\n".join(lines) + "\n")


def temview_table(path, out):
    if not path.exists():
        out.write_text("\\emph{(results pending)}\n")
        return
    R = json.loads(path.read_text())
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             "variant & seeds & mean score & worst & acquisitions \\\\", "\\midrule"]
    for v in ("plain", "robust"):
        rr = [r for r in R if r["variant"] == v]
        if rr:
            lines.append(f"{v} & {len(rr)} & {statistics.mean(r['score'] for r in rr):.1f} & "
                         f"{min(r['score'] for r in rr)} & {min(r['used'] for r in rr)}--{max(r['used'] for r in rr)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    out.write_text("\n".join(lines) + "\n")


L200 = {"coherent": "coherent (as TEM-view)", "source 0.7 A": "source 0.7\\,\\AA{} FWHM",
        "source 1.5 A": "source 1.5\\,\\AA{} FWHM", "chromatic 1 nm": "chromatic $\\sigma_\\Delta=1$\\,nm",
        "chromatic 2.5 nm": "chromatic $\\sigma_\\Delta=2.5$\\,nm",
        "source 0.7 A + chrom 1 nm": "source 0.7\\,\\AA{} + chromatic 1\\,nm"}
L30 = {"30 kV coherent": "coherent", "30 kV source 0.7 A": "source 0.7\\,\\AA{} FWHM",
       "30 kV chrom cold FEG": "chromatic, cold FEG ($\\sigma_\\Delta=7.6$\\,nm)",
       "30 kV chrom Schottky": "chromatic, Schottky ($\\sigma_\\Delta=31$\\,nm)",
       "30 kV source 0.7 A + cold FEG": "source 0.7\\,\\AA{} + cold FEG"}
coherence_table(HERE / "coherence_results.json", HERE / "tab_coherence200.tex", L200)
coherence_table(HERE / "coherence_results_30kV.json", HERE / "tab_coherence30.tex", L30)
temview_table(HERE / "lowkv_temview_80kV.json", HERE / "tab_temview80.tex")
print("tables written")
