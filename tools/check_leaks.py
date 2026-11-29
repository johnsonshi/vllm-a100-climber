#!/usr/bin/env python3
"""Fail if any environment-specific secret or identifier from .env would enter git.

Usage:
  python3 tools/check_leaks.py --staged    check staged paths and contents (pre-commit)
  python3 tools/check_leaks.py --history   check all reachable blobs and commits (pre-push)
"""

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EMAIL_SUFFIX = "@users.noreply.github.com"
MIN_LEN = 4


def resolve_env_file(repo: Path = REPO) -> Path:
    """Locate `.env` in `repo`, falling back to the main checkout when inside a git worktree."""
    direct = repo / ".env"
    if direct.exists():
        return direct
    try:
        common = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--git-common-dir"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        common_path = Path(common)
        if not common_path.is_absolute():
            common_path = (repo / common_path).resolve()
        fallback = common_path.parent / ".env"
        if fallback.exists():
            return fallback
    except Exception:
        pass
    return direct


def read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        v = v.strip().strip('"').strip("'")
        values[k.strip()] = v
    return values


def collect_needles(values: dict[str, str]) -> list[str]:
    skip_keys = {
        "CLIMBER_NAMESPACE",
        "CLIMBER_SOURCE_IMAGE",
        "CLIMBER_IMAGE_REPO",
        "CLIMBER_IMAGE_TAG",
        "CLIMBER_ACR_SCOPE_MAP",
        "CLIMBER_ACR_TOKEN",
        "CLIMBER_PULL_SECRET",
        "CLIMBER_VLLM_FORK",
    }
    found: set[str] = set()
    for key, value in values.items():
        if not key.startswith("CLIMBER_") or key in skip_keys:
            continue
        for part in value.replace("=", ",").split(","):
            part = part.strip().lower()
            if len(part) >= MIN_LEN:
                found.add(part)
    return sorted(found)


def hits(data: bytes, needles: list[str]) -> list[str]:
    low = data.lower()
    return [n for n in needles if n.encode() in low]


def git(*args: str, stdin: bytes | None = None) -> bytes:
    return subprocess.run(
        ["git", "-C", str(REPO), *args],
        input=stdin,
        capture_output=True,
        check=True,
    ).stdout


def check_staged(needles: list[str]) -> list[str]:
    problems: list[str] = []
    out = git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").decode()
    for name in filter(None, out.split("\0")):
        if name == ".env":
            problems.append("refusing to commit .env")
            continue
        for n in hits(name.encode(), needles):
            problems.append(f"staged path {name} contains {n!r}")
        for n in hits(git("show", f":{name}"), needles):
            problems.append(f"staged {name} contains {n!r}")
    return problems


def check_history(needles: list[str]) -> list[str]:
    problems: list[str] = []
    paths: dict[str, str] = {}
    # Scan all pushable refs (branches, tags, remotes); exclude local-only refs/copilot/* checkpoints.
    rev_out = git("rev-list", "--objects", "--branches", "--tags", "--remotes").decode()
    if not rev_out.strip():
        return problems
    for line in rev_out.splitlines():
        sha, _, path = line.partition(" ")
        paths[sha] = path
        for n in hits(path.encode(), needles):
            problems.append(f"path {path} contains {n!r}")
    batch = git("cat-file", "--batch", stdin=("\n".join(paths) + "\n").encode())
    pos = 0
    while pos < len(batch):
        end = batch.index(b"\n", pos)
        sha, kind, size = batch[pos:end].decode().split()
        body = batch[end + 1 : end + 1 + int(size)]
        pos = end + 2 + int(size)
        if kind == "blob":
            for n in hits(body, needles):
                problems.append(f"{paths[sha] or sha} ({sha[:8]}) contains {n!r}")
        elif kind == "commit":
            head, _, message = body.partition(b"\n\n")
            for row in head.decode(errors="replace").splitlines():
                if row.startswith(("author ", "committer ")):
                    email = row[row.find("<") + 1 : row.find(">")]
                    if not email.endswith(EMAIL_SUFFIX):
                        problems.append(
                            f"commit {sha[:8]} email {email!r} is not a GitHub noreply address"
                        )
            for n in hits(message, needles):
                problems.append(f"commit {sha[:8]} message contains {n!r}")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--staged", action="store_true")
    ap.add_argument("--history", action="store_true")
    args = ap.parse_args()
    needles = collect_needles(read_env(resolve_env_file(REPO)))
    if not needles:
        sys.exit("check_leaks: no .env values found; copy .env.example to .env first")
    problems = check_staged(needles) if args.staged else check_history(needles)
    for p in problems:
        print("check_leaks:", p, file=sys.stderr)
    if problems:
        sys.exit(f"check_leaks: {len(problems)} problem(s); scrub before committing.")
    mode = "staged files" if args.staged else "all reachable history"
    print(f"check_leaks: clean ({mode}, {len(needles)} terms)")


if __name__ == "__main__":
    main()
