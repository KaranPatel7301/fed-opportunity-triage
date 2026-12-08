"""Compare an older revision with this one on identical evidence.

    python evals/compare_revisions.py --old 19aca7e --repeat 3 --as-of 2026-12-08

Both revisions make fresh Claude calls (unless --mode says otherwise) against the same inputs:
- the bundled award corpus, from an empty cache per revision, so no cached live USAspending rows
  can leak in (the older revision has no --data flag; an empty cache in offline mode is the same)
- the same bidder profile: this revision's capability_profile.yaml is copied into the old checkout
  (older code reads only the fields it knows; the judge sees the same company facts)
- the same pinned date

Each revision writes its own report; both land in evals/results/ with the revision in the name.
Compare the per-repetition tables: decision, total, components, and the award IDs each run used.
The older report computes agreement with its own, older rule (errored repetitions dropped), so
read its per-repetition table rather than its agreement line.
API keys come from this checkout's .env and are never printed.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILE = "skills/capability-fit/capability_profile.yaml"


def _env(cache: Path) -> dict[str, str]:
    env = dict(os.environ)
    try:
        from dotenv import dotenv_values

        env |= {k: v for k, v in dotenv_values(ROOT / ".env").items() if v is not None}
    except ImportError:
        pass
    env |= {"TRIAGE_MODE": "offline", "TRIAGE_AWARD_SOURCE": "fixtures", "TRIAGE_CACHE_DIR": str(cache)}
    return env


def _run(checkout: Path, args: list[str], cache: Path, tag: str) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    env = _env(cache) | {"PYTHONPATH": str(checkout / "src")}
    print(f"\n=== {tag}: {checkout}", flush=True)
    out = subprocess.run([sys.executable, str(checkout / "evals" / "run_evals.py"), *args],
                         cwd=checkout, env=env, capture_output=True, text=True)
    if out.returncode != 0:
        print(out.stdout[-2000:], out.stderr[-4000:], sep="\n")
        raise SystemExit(f"{tag} eval failed")
    saved = Path(out.stdout.strip().splitlines()[-1].removeprefix("Saved "))
    dest = ROOT / "evals" / "results" / f"{datetime.now():%Y%m%d-%H%M%S}-{tag}-{saved.name}"
    dest.parent.mkdir(exist_ok=True)
    shutil.copy(saved, dest)
    section = out.stdout.split("## Per repetition")[0].split("## Per notice")[-1]
    print(section.strip())
    return dest


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--old", required=True, help="older revision, e.g. 19aca7e (baseline code plus this harness)")
    p.add_argument("--mode", default="fresh", choices=["fresh", "replay", "scripted"])
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--as-of", default="2026-12-08")
    a = p.parse_args()
    common = ["--mode", a.mode, "--repeat", str(a.repeat), "--as-of", a.as_of]

    work = Path(tempfile.mkdtemp(prefix="triage-compare-"))
    old = work / "old"
    subprocess.run(["git", "-C", str(ROOT), "worktree", "add", "-q", "--detach", str(old), a.old], check=True)
    try:
        shutil.copy(ROOT / PROFILE, old / PROFILE)  # same bidder on both sides
        old_report = _run(old, common, work / "cache-old", f"old-{a.old}")
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
        new_report = _run(ROOT, [*common, "--data", "fixtures"], work / "cache-new", f"new-{head}")
    finally:
        subprocess.run(["git", "-C", str(ROOT), "worktree", "remove", "--force", str(old)], check=False)
    print(f"\nReports:\n  {old_report}\n  {new_report}")


if __name__ == "__main__":
    main()
