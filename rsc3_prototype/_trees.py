"""Where a before-tree comes from, for the tools that compare one checkout against another.

Every two-tree claim this codec makes - "byte-identical with the flag off", "worth X dB at matched
rate" - is only as good as the checkout it compares against, and a worktree left over from last
month is how a gate starts measuring a tree nobody meant to compare to. So the ref comes from git
rather than from a path someone remembered: `RSC_PREV` still wins when you want to name the tree,
and the default is HEAD while the change is still uncommitted and HEAD~1 once it is committed.

The checkout lives under the session's temp folder, because it is an instrument and not something
anyone should have to clean out of the repo. It is reset to the resolved ref on every run, so the
same script run twice against two different changes compares two different things, correctly.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def git(*args):
    r = subprocess.run(["git", "-C", ROOT, *[str(a) for a in args]], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError((r.stdout + r.stderr).strip()[-300:])
    return r.stdout.strip()


def resolve(ref=None):
    """Which commit the before-tree is: a named ref, HEAD if work is uncommitted, else HEAD~1."""
    if ref:
        return git("rev-parse", "--short", f"{ref}^{{commit}}")
    if git("status", "--porcelain").strip():
        return git("rev-parse", "--short", "HEAD")
    return git("rev-parse", "--short", "HEAD~1")


def prev_tree(ref=None, quiet=False):
    """A checkout of the resolved ref, created on first use and reset to it every run after."""
    want = resolve(ref)
    path = os.path.join(os.environ.get("TEMP", "/tmp"), "opencode", f"rsc-prev-{want}")
    if os.path.isdir(path):
        r = subprocess.run(["git", "-C", path, "checkout", "-q", "--detach", want],
                           capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"the before-tree at {path} will not move to {want}: {r.stderr.strip()[-200:]}\n"
                     f"an instrument is not a scratch pad: delete that directory and let this run "
                     f"build a new one")
    else:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        r = subprocess.run(["git", "-C", ROOT, "worktree", "add", "-q", "--detach", path, want],
                           capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"cannot create a before-tree for {want}: {r.stderr.strip()[-200:]}")
    if not quiet:
        print(f"before-tree {want}", flush=True)
    inner = os.path.join(path, "rsc3_prototype")
    return inner if os.path.isdir(inner) else path


def check(path):
    """Fail the way a gate should: not a traceback about a missing instrument."""
    if not os.path.isdir(path):
        sys.exit(f"no before-tree at {path}")
