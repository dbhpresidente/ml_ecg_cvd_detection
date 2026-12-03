"""check_latex.py — static analysis for main.tex and references.bib"""
import re, sys

TEX = "F:/dbh/repos/ml_ecg_cvd_detection/paper/main.tex"
BIB = "F:/dbh/repos/ml_ecg_cvd_detection/paper/references.bib"

with open(TEX, encoding="utf-8") as f:
    lines = f.readlines()

stack  = []
errors = []
warns  = []

# patterns
env_begin = re.compile(r'\\begin\{(\w+\*?)\}')
env_end   = re.compile(r'\\end\{(\w+\*?)\}')
cite_pat  = re.compile(r'\\cite\{([^}]+)\}')
label_pat = re.compile(r'\\label\{([^}]+)\}')
ref_pat   = re.compile(r'\\ref\{([^}]+)\}')
pkg_pat   = re.compile(r'\\usepackage(?:\[[^\]]*\])?\{([^}]+)\}')

TRACK = {
    'document','abstract','IEEEkeywords',
    'itemize','enumerate','equation',
    'figure','figure*','table','table*',
    'tabular','tikzpicture','scope','algorithm'
}

cites  = set()
labels = set()
refs   = set()
pkgs   = set()

for i, raw in enumerate(lines, 1):
    line = re.sub(r'(?<!\\)%.*', '', raw)   # strip comments

    for m in env_begin.finditer(line):
        name = m.group(1)
        if name in TRACK:
            stack.append((name, i))

    for m in env_end.finditer(line):
        name = m.group(1)
        if name in TRACK:
            if stack and stack[-1][0] == name:
                stack.pop()
            else:
                errors.append(f"L{i}: unexpected \\end{{{name}}}  stack={stack}")

    for m in cite_pat.finditer(line):
        for k in m.group(1).split(','):
            cites.add(k.strip())

    for m in label_pat.finditer(line):
        labels.add(m.group(1).strip())

    for m in ref_pat.finditer(line):
        refs.add(m.group(1).strip())

    for m in pkg_pat.finditer(line):
        pkgs.add(m.group(1).strip())

if stack:
    errors.append(f"Unclosed environments: {stack}")

undefined_refs = refs - labels
if undefined_refs:
    errors.append(f"\\ref with no matching \\label: {undefined_refs}")

# --- Check bib keys ---
bib_keys = set()
with open(BIB, encoding="utf-8") as f:
    for line in f:
        m = re.match(r'@\w+\{(\S+),', line.strip())
        if m:
            bib_keys.add(m.group(1))

missing_cites = cites - bib_keys
if missing_cites:
    errors.append(f"\\cite keys NOT in .bib: {missing_cites}")

unused_bib = bib_keys - cites
if unused_bib:
    warns.append(f"Unused .bib entries: {unused_bib}")

# --- Check xspace package ---
if 'xspace' not in pkgs:
    errors.append("xspace package not loaded but \\xspace is used in macros")

# --- Report ---
print("=" * 60)
print("LaTeX static check — main.tex")
print("=" * 60)

if errors:
    print(f"\n[ERRORS] {len(errors)} issue(s) to fix before compilation:")
    for e in errors:
        print(f"  X {e}")
else:
    print("\n[OK] No structural errors detected")

if warns:
    print(f"\n[WARNINGS] {len(warns)}:")
    for w in warns:
        print(f"  ! {w}")

print(f"\n[INFO]")
print(f"  Packages loaded : {sorted(pkgs)}")
print(f"  Cite keys used  : {len(cites)} — {sorted(cites)}")
print(f"  Labels defined  : {sorted(labels)}")
print(f"  Refs used       : {sorted(refs)}")
print(f"  Bib entries     : {len(bib_keys)}")
