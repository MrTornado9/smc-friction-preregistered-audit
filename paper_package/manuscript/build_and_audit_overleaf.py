"""
Assembles paper_package/manuscript/overleaf_bundle/ and runs a comprehensive LaTeX & prose audit.
Strictly read-only against all core project files outside paper_package/manuscript/.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

LAB_ROOT = Path(os.environ.get("AURION_V18_ROOT", str(Path(__file__).resolve().parents[2])))
PKG_ROOT = LAB_ROOT / "paper_package"
MS_DIR = PKG_ROOT / "manuscript"
BUNDLE_DIR = MS_DIR / "overleaf_bundle"
EXPECTED_SHA256 = "22869ae3bea4c8ad115fa3013ce62439179eb36c4c5da2e306d8f00c27a2b0a3"
EXPECTED_BIB_COUNT = 45

BANNED_PATTERNS = [
    r"\bdelve\w*\b",
    r"\btapestry\b",
    r"\blandscape\b",
    r"\bever-evolving\b",
    r"\bpivotal\b",
    r"\bparamount\b",
    r"\bgroundbreaking\b",
    r"\bunprecedented\b",
    r"\bholistic\b",
    r"nuanced interplay",
    r"sheds?\s+light\s+on",
    r"\bunderscor\w*\b",
    r"\bharness\w*\b",
    r"\bleverag(?:es|ed|ing)\b",
    r"\bnotably\b",
    r"it is worth noting",
    r"in conclusion,?\s+it is evident",
    r"comprehensive framework",
    r"\bmeticulous\w*\b",
    r"cutting-edge",
    r"game-changer",
    r"\bseamlessly\b",
]

INTERNAL_TERMS = [
    r"\bAurion\b",
    r"STRICTLY_VIRGIN",
    r"VIRGIN\s*6",
    r"P_VIRGIN6",
    r"vault_dev",
    r"\bv14\b",
    r"\bv15\b",
    r"\bv16\b",
    r"\bv18\b",
]

# Readable typography sizing for single-column 0.85in margins (6.8in textwidth) without \resizebox font-crushing
TABLE_TYPOGRAPHY = {
    "tab1_exp1_conformal_ablation.tex": ("\\footnotesize", "3.2pt"),
    "tab1b_exp1_conformal_sweep.tex": ("\\footnotesize", "3.2pt"),
    "tab1c_exp1_stat_tests.tex": ("\\footnotesize", "3.2pt"),
    "tab2_exp2_oukhouya_replication.tex": ("\\scriptsize", "2.6pt"),
    "tab3_exp3_logo_feature_ablation.tex": ("\\footnotesize", "3.5pt"),
    "tab4_exp4_killzone_volbars_stats.tex": ("\\footnotesize", "3.0pt"),
    "tab5_exp5_smc_sensitivity_grid.tex": ("\\footnotesize", "4.5pt"),
    "tab6_exp6_limitations_cost_audit.tex": ("\\footnotesize", "3.8pt"),
    "tab7_r3_forward_oof_and_spread.tex": ("\\scriptsize", "2.6pt"),
}


def _convert_table_single_column(tex: str, fname: str) -> str:
    out = tex.replace("\\begin{table*}[t]", "\\begin{table}[htbp]")
    out = out.replace("\\begin{table}[t]", "\\begin{table}[htbp]")
    out = out.replace("\\end{table*}", "\\end{table}")
    font_cmd, tabcolsep = TABLE_TYPOGRAPHY.get(fname, ("\\footnotesize", "3.5pt"))
    style_block = f"{font_cmd}\n\\setlength{{\\tabcolsep}}{{{tabcolsep}}}\n\\begin{{tabular}}"
    if "\\setlength{\\tabcolsep}" not in out:
        out = out.replace("\\begin{tabular}", style_block, 1)
    return out


def build_bundle() -> None:
    (BUNDLE_DIR / "figures").mkdir(parents=True, exist_ok=True)
    (BUNDLE_DIR / "tables").mkdir(parents=True, exist_ok=True)

    shutil.copy2(MS_DIR / "main.tex", BUNDLE_DIR / "main.tex")
    shutil.copy2(MS_DIR / "references.bib", BUNDLE_DIR / "references.bib")

    # Copy all 9 vector PDF figures
    for pdf in sorted((PKG_ROOT / "figures").glob("fig*.pdf")):
        shutil.copy2(pdf, BUNDLE_DIR / "figures" / pdf.name)

    # Copy and format all 8 booktabs tables cleanly for 0.85in single-column layout (zero \resizebox!)
    for tp in sorted((PKG_ROOT / "tables").glob("tab*.tex")):
        raw = tp.read_text(encoding="utf-8")
        adapted = _convert_table_single_column(raw, tp.name)
        (BUNDLE_DIR / "tables" / tp.name).write_text(adapted, encoding="utf-8")

    # Package flat Overleaf-ready zip archive (strictly source .tex, .bib, and .pdf files)
    zip_path = MS_DIR / "overleaf_bundle_R4.zip"
    bundle_files = [
        p for p in sorted(BUNDLE_DIR.rglob("*"))
        if p.is_file() and p.suffix.lower() in {".tex", ".bib", ".pdf"}
    ]
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in bundle_files:
            zf.write(p, p.relative_to(BUNDLE_DIR).as_posix())
    print(f"  Packaged {zip_path.name} ({zip_path.stat().st_size / 1024:.1f} KB, {len(bundle_files)} files)")


def _strip_latex_for_prose_scan(s: str) -> str:
    """Strip comments and LaTeX structural commands (e.g. \\begin{landscape}) while keeping English prose."""
    s = re.sub(r"(?<!\\)%.*", "", s)
    s = re.sub(r"\\(?:begin|end|usepackage|documentclass)\*?(?:\[[^\]]*\])?\{[^}]*\}", " ", s)
    return s


def _count_prose_words(s: str) -> int:
    s = re.sub(r"(?<!\\)%.*", "", s)
    s = re.sub(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", " ", s, flags=re.S)
    s = re.sub(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", " ", s, flags=re.S)
    s = re.sub(r"\\begin\{equation\*?\}.*?\\end\{equation\*?\}", " ", s, flags=re.S)
    s = re.sub(r"\\\[.*?\\\]", " ", s, flags=re.S)
    s = re.sub(r"\\begin\{tcolorbox\}\[[^\]]*\]", " ", s)
    s = re.sub(r"(?<!\\)\$[^$]*(?<!\\)\$", " MATH ", s)
    for cmd in ("label", "ref", "eqref", "input", "includegraphics", "bibliographystyle", "bibliography", "addcontentsline", "definecolor", "captionsetup", "usepackage", "documentclass"):
        s = re.sub(rf"\\{cmd}\*?(?:\[[^\]]*\])?\{{[^}}]*\}}", " ", s)
    s = re.sub(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{[^}]+\}", " Author ", s)
    s = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", s)
    s = re.sub(r"[{}~\\]", " ", s)
    return len([t for t in s.split() if re.search(r"[A-Za-z0-9]", t)])


def _check_balanced_braces(text: str, name: str) -> list[str]:
    errs = []
    depth = 0
    for ln, line in enumerate(text.splitlines(), 1):
        clean = re.sub(r"(?<!\\)%.*", "", line)
        i = 0
        while i < len(clean):
            ch = clean[i]
            if ch == "\\" and i + 1 < len(clean):
                i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth < 0:
                    errs.append(f"{name}:{ln} negative brace depth")
                    depth = 0
            i += 1
    if depth != 0:
        errs.append(f"{name}: unbalanced braces at EOF (depth={depth})")
    return errs


def _check_balanced_envs(text: str, name: str) -> list[str]:
    errs = []
    stack: list[tuple[str, int]] = []
    for ln, line in enumerate(text.splitlines(), 1):
        clean = re.sub(r"(?<!\\)%.*", "", line)
        for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", clean):
            kind, env = m.group(1), m.group(2)
            if kind == "begin":
                stack.append((env, ln))
            else:
                if not stack or stack[-1][0] != env:
                    errs.append(f"{name}:{ln} mismatched \\end{{{env}}} (stack={stack[-3:]})")
                else:
                    stack.pop()
    if stack:
        errs.append(f"{name}: unclosed environments {stack}")
    return errs


def _check_unescaped(text: str, name: str) -> list[str]:
    errs = []
    in_eq = False
    in_tabular = False
    for ln, line in enumerate(text.splitlines(), 1):
        if re.search(r"\\begin\{(equation\*?|align\*?)\}", line) or line.strip() == "\\[":
            in_eq = True
        if re.search(r"\\begin\{tabular", line):
            in_tabular = True
        if in_eq:
            if re.search(r"\\end\{(equation\*?|align\*?)\}", line) or line.strip() == "\\]":
                in_eq = False
            continue
        clean = re.sub(r"(?<!\\)%.*", "", line)
        clean = re.sub(r"(?<!\\)\$[^$]*(?<!\\)\$", "", clean)
        for cmd in ("label", "ref", "eqref", "cite", "citet", "citep", "citealt", "citeauthor", "citeyear", "includegraphics", "input", "bibliography", "bibliographystyle", "url", "href", "nolinkurl"):
            clean = re.sub(rf"\\{cmd}\*?(?:\[[^\]]*\])*(\{{[^}}]*\}})+", "", clean)
        if re.search(r"(?<!\\)%", clean):
            errs.append(f"{name}:{ln} unescaped %: {line.strip()}")
        if re.search(r"(?<!\\)_", clean):
            errs.append(f"{name}:{ln} unescaped _: {line.strip()}")
        if (not in_tabular) and re.search(r"(?<!\\)&", clean):
            errs.append(f"{name}:{ln} unescaped & outside tabular: {line.strip()}")
        if re.search(r"(?<!\\)\$", clean):
            errs.append(f"{name}:{ln} unmatched $: {line.strip()}")
        if re.search(r"\\end\{tabular", line):
            in_tabular = False
    return errs


def audit() -> int:
    # 1) Verify original SHA-256 seal
    sp = LAB_ROOT / "reports" / "v18_stage3b_preregistration_sealed.json"
    hp = LAB_ROOT / "reports" / "v18_stage3b_preregistration.sha256"
    actual_sha = hashlib.sha256(sp.read_bytes()).hexdigest().lower()
    stored_sha = hp.read_text(encoding="utf-8").strip().split()[0].lower()
    assert actual_sha == EXPECTED_SHA256 and stored_sha == EXPECTED_SHA256, "SEAL TAMPER!"

    main_txt = (BUNDLE_DIR / "main.tex").read_text(encoding="utf-8")
    bib_txt = (BUNDLE_DIR / "references.bib").read_text(encoding="utf-8")

    # 2) Word counts
    body = main_txt.split("\\begin{document}")[1]
    main_part = body.split("\\appendix")[0]
    app_part = body.split("\\appendix")[1] if "\\appendix" in body else ""

    main_prose_words = _count_prose_words(main_part)
    app_prose_words = _count_prose_words(app_part)
    abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_part, flags=re.S)
    abs_words = _count_prose_words(abs_m.group(1)) if abs_m else 0

    print("=== WORD COUNT AUDIT ===")
    print(f"  Abstract words          : {abs_words}")
    print(f"  Main prose (excl tables): {main_prose_words}")
    print(f"  Appendix prose          : {app_prose_words}")
    sec_splits = re.split(r"\\section\*?\{([^}]+)\}", main_part)
    for idx in range(1, len(sec_splits) - 1, 2):
        stitle = sec_splits[idx]
        sbody = sec_splits[idx + 1]
        sw = _count_prose_words(sbody)
        print(f"    - {stitle:58s}: {sw:4d} words")

    issues: list[str] = []

    # 3) Banned AI-slop, internal terms, possessive citations, literal p=0.000, markdown ticks
    prose_scan = _strip_latex_for_prose_scan(main_txt)
    for pat in BANNED_PATTERNS:
        hits = re.findall(pat, prose_scan, flags=re.I)
        if hits:
            issues.append(f"BANNED WORD hit ({pat}): {hits}")
    for pat in INTERNAL_TERMS:
        hits = re.findall(pat, main_txt, flags=re.I)
        if hits:
            issues.append(f"INTERNAL TERM hit ({pat}): {hits}")
    poss_cites = re.findall(r"\\citet\*?(?:\[[^\]]*\])*\{[^}]+\}'s", main_txt)
    if poss_cites:
        issues.append(f"POSSESSIVE \\citet{{...}}'s found: {poss_cites}")
    md_ticks = re.findall(r"(?<!`)`[A-Za-z0-9_.\-+]+`", main_txt)
    if md_ticks:
        issues.append(f"MARKDOWN BACKTICKS found: {md_ticks}")
    if "\\resizebox" in main_txt:
        issues.append("main.tex still contains \\resizebox (should use clean font/landscape layout)")

    # 4) BibTeX & Citations (strict 38/38 check)
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+)\s*,", bib_txt))
    cites: set[str] = set()
    for m in re.findall(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", main_txt):
        for k in m.split(","):
            cites.add(k.strip())
    missing_bib = cites - bib_keys
    uncited_bib = bib_keys - cites
    non_ascii_bib = [ch for ch in bib_txt if ord(ch) > 127]
    if len(bib_keys) != EXPECTED_BIB_COUNT:
        issues.append(f"EXPECTED {EXPECTED_BIB_COUNT} BIB ENTRIES, FOUND {len(bib_keys)}")
    if missing_bib:
        issues.append(f"MISSING BIB KEYS: {missing_bib}")
    if uncited_bib:
        issues.append(f"UNCITED BIB KEYS: {sorted(uncited_bib)}")
    if non_ascii_bib:
        issues.append(f"NON-ASCII CHARS IN BIB: {set(non_ascii_bib)}")

    print(f"\n=== CITATIONS & BIBLIOGRAPHY ===")
    print(f"  Verified BibTeX entries : {len(bib_keys)} / {EXPECTED_BIB_COUNT}")
    print(f"  Unique keys cited       : {len(cites)} (uncited: {sorted(uncited_bib)})")

    # 5) Resolve \includegraphics and \input inside overleaf_bundle/
    all_tex_files = [BUNDLE_DIR / "main.tex"]
    figs_used = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", main_txt)
    inputs_used = re.findall(r"\\input\{([^}]+)\}", main_txt)
    for f in figs_used:
        fp = BUNDLE_DIR / f
        if not fp.exists() or fp.stat().st_size < 5000:
            issues.append(f"MISSING/TINY FIGURE: {f}")
    for inp in inputs_used:
        ip = BUNDLE_DIR / inp
        if not ip.exists() or ip.stat().st_size < 100:
            issues.append(f"MISSING INPUT TABLE: {inp}")
        else:
            all_tex_files.append(ip)
    print(f"\n=== FIGURES & TABLES IN OVERLEAF BUNDLE ===")
    print(f"  Figures linked & valid  : {len(figs_used)} / 9")
    print(f"  External tables linked  : {len(inputs_used)} / 9")

    # 6) Resolve all \ref & \eqref against all \label across main.tex + input tables
    combined = "\n".join(p.read_text(encoding="utf-8") for p in all_tex_files)
    labels = set(re.findall(r"\\label\{([^}]+)\}", combined))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", combined))
    missing_refs = refs - labels
    if missing_refs:
        issues.append(f"UNDEFINED REFS: {missing_refs}")
    print(f"  Total labels / refs     : {len(labels)} labels, {len(refs)} unique refs (undefined: {len(missing_refs)})")

    # 7) Syntax, braces, envs, unescaped chars, and zero literal p=0.000
    for tf in all_tex_files:
        txt = tf.read_text(encoding="utf-8")
        if re.search(r"\bp\s*=\s*0\.000\b", txt):
            issues.append(f"LITERAL p=0.000 found in {tf.name} (use <0.001 per Phipson & Smyth 2010)")
        if "p=$<$" in txt:
            issues.append(f"UGLY p=$<$ typo in {tf.name}")
        if tf.name != "main.tex" and "\\resizebox" in txt:
            issues.append(f"External table {tf.name} still uses \\resizebox")
        issues.extend(_check_balanced_braces(txt, tf.name))
        issues.extend(_check_balanced_envs(txt, tf.name))
        issues.extend(_check_unescaped(txt, tf.name))

    print(f"\n=== AUDIT VERDICT ===")
    print(f"  SHA-256 Seal Intact     : {actual_sha}")
    if issues:
        print(f"  ISSUES FOUND ({len(issues)}):")
        for it in issues:
            print(f"    [FAIL] {it}")
        return 1
    print("  ALL CHECKS PASSED (0 ERRORS)!")
    return 0


if __name__ == "__main__":
    build_bundle()
    sys.exit(audit())
