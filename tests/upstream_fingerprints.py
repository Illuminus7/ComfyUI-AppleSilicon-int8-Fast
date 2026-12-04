"""Print the fingerprints of the upstream functions this pack replaces, per ComfyUI version.

    python tests/upstream_fingerprints.py /path/to/ComfyUI [rev ...]

With no revs it reads the working tree. Use it after a ComfyUI release: a function whose
fingerprint changed needs its override in _patches/ reviewed against the upstream diff, and
the new fingerprint added to _patches/_upstream.py KNOWN once the override matches it.
"""
import ast
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _patches._upstream import KNOWN, find_def, fingerprint_node  # noqa: E402


def _source(repo, rev, path):
    if rev is None:
        with open(os.path.join(repo, path)) as f:
            return f.read()
    r = subprocess.run(["git", "-C", repo, "show", f"{rev}:{path}"], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def fingerprints(repo, rev=None):
    """{key: fingerprint or None} for every KNOWN key at rev (None: the working tree)."""
    out, trees = {}, {}
    for key in KNOWN:
        module, qualname = key.split(":")
        path = module.replace(".", "/") + ".py"
        if path not in trees:
            src = _source(repo, rev, path)
            trees[path] = ast.parse(src) if src else None
        node = find_def(trees[path], qualname) if trees[path] is not None else None
        out[key] = fingerprint_node(node) if node is not None else None
    return out


def main(argv):
    repo, revs = argv[0], argv[1:] or [None]
    for rev in revs:
        print(f"== {rev or 'working tree'}")
        for key, fp in fingerprints(repo, rev).items():
            mark = "known" if fp in KNOWN[key] else ("absent" if fp is None else "CHANGED")
            print(f"  {mark:8s} {fp or '-':16s} {key}")


if __name__ == "__main__":
    main(sys.argv[1:])
