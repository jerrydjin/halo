"""Build a copy of what modal_pivot_eval.py's image puts under /code, applying the SAME ignore patterns, so the real-path preflight can run
against the image's actual file set (catches a runtime file the ignore lists drop). LOCAL, no Modal. Usage: python image_tree.py <dest>"""
import fnmatch, os, shutil, sys
from pathlib import Path
ST = Path(__file__).resolve().parents[3]; MD = ST / "round2" / "pivot" / "modal"; PV = ST / "round2" / "pivot"
def ign(names, pats): return {n for n in names if any(fnmatch.fnmatch(n, p) for p in pats)}
def copy(src, dst, pats): shutil.copytree(src, dst, ignore=lambda d, names: ign(names, pats))
def build(dest):
    d = Path(dest); shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    copy(ST / "interp", d / "interp", ["gt_*.json", "__pycache__", "tools_r0.py"]); copy(ST / "hcr", d / "hcr", ["__pycache__", "*.json"])
    copy(ST / "eval", d / "eval", ["__pycache__"]); copy(ST / "ladder", d / "ladder", ["__pycache__", "tok", "*.json", "*.txt", "*.md", "*.sh"])
    (d / "round2").mkdir(); shutil.copy(ST / "round2" / "r2_second_pass.py", d / "round2"); (d / "scripts").mkdir(); shutil.copy(ST / "scripts" / "regress.py", d / "scripts")
    for f in ("pivot_stage_eval.py", "pivot_modal_lib.py"): shutil.copy(MD / f, d / f)
    return str(d)
if __name__ == "__main__": print(build(sys.argv[1]))
