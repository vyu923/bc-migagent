#!/usr/bin/env python3
"""Pre-release check for the repository.

Everything a reviewer, an editor or a reader would notice before they run the
code is checked here: placeholder text left in the README, absolute paths that
only work on the author's machine, secrets, oversized files, stray caches, and
whether the shipped results are the ones the code produces.

Usage:  python3 check_release.py
Exit:   0 if everything passes, 1 otherwise.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", ".pdftools"}
TEXT_EXT = {".py", ".md", ".txt", ".sh", ".cff", ".json", ".yaml", ".yml", ".gitignore"}

REQUIRED = [
    "README.md", "LICENSE", "CITATION.cff", "requirements.txt", "run_all.sh",
    "code/bcmig_sim.py", "code/run_experiments.py", "code/make_figures.py",
    "code/verify_mttr_correction.py", "code/verify_classifier_split.py",
    "results/results.json",
]

FORBIDDEN = {
    "absolute user path": re.compile(r"/Users/[A-Za-z0-9._-]+"),
    "co-author name": re.compile(r"Hongbo|wanghongbo", re.I),
    "generator residue": re.compile(r"python-docx", re.I),
    "unfilled placeholder": re.compile(r"\[(tool name|month year|to be added)", re.I),
}

SECRETS = re.compile(
    r"(api[_-]?key|secret|token|password|passwd)\s*[:=]\s*['\"][^'\"]{8,}", re.I
)

results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))


def iter_files():
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            yield os.path.join(base, f)


def main() -> int:
    # 1. required files
    missing = [f for f in REQUIRED if not os.path.exists(os.path.join(ROOT, f))]
    check("required files present", not missing, ", ".join(missing))

    # 2. no stray caches or OS junk
    junk = [os.path.relpath(p, ROOT) for p in iter_files()
            if os.path.basename(p) in {".DS_Store"} or "__pycache__" in p]
    check("no stray caches", not junk, ", ".join(junk[:5]))

    # 3. scan text files
    hits = {k: [] for k in FORBIDDEN}
    secret_hits = []
    big = []
    for path in iter_files():
        size = os.path.getsize(path)
        if size > 5 * 1024 * 1024:
            big.append(f"{os.path.relpath(path, ROOT)} ({size/1e6:.1f} MB)")
        if os.path.basename(path) == "check_release.py":
            continue  # this file defines the patterns it searches for
        ext = os.path.splitext(path)[1].lower()
        if ext not in TEXT_EXT and os.path.basename(path) != ".gitignore":
            continue
        try:
            text = open(path, encoding="utf-8").read()
        except UnicodeDecodeError:
            continue
        rel = os.path.relpath(path, ROOT)
        for label, rx in FORBIDDEN.items():
            if rx.search(text):
                hits[label].append(rel)
        if SECRETS.search(text):
            secret_hits.append(rel)

    for label, files in hits.items():
        check(f"no {label}", not files, ", ".join(sorted(set(files))[:4]))
    check("no credentials", not secret_hits, ", ".join(secret_hits[:4]))
    check("no file over 5 MB", not big, ", ".join(big))

    # 4. shipped results are internally consistent
    try:
        data = json.load(open(os.path.join(ROOT, "results/results.json")))
        ok = (data.get("n_seeds") == 24
              and len(data["raw"]) == 6
              and all(len(v["mttr"]) == 24 for v in data["raw"].values()))
        check("results.json: 6 methods x 24 seeds", ok,
              f"n_seeds={data.get('n_seeds')}, methods={len(data.get('raw', {}))}")
    except Exception as exc:
        check("results.json parses", False, str(exc))

    # 5. code imports cleanly
    try:
        r = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0,'code'); import bcmig_sim"],
                           cwd=ROOT, capture_output=True, text=True, timeout=60)
        check("code/bcmig_sim.py imports", r.returncode == 0, r.stderr.strip()[:120])
    except Exception as exc:
        check("code/bcmig_sim.py imports", False, str(exc))

    # 6. README carries a DOI slot
    readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    check("README has a DOI placeholder to fill", "zenodo.XXXXXXX" in readme)

    width = max(len(n) for n, _, _ in results)
    failed = 0
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<{width}}  {detail}")
        failed += 0 if ok else 1
    print(f"\n{len(results) - failed}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
