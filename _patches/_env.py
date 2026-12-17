"""Every environment variable the pack reads or sets goes through this module.

Settings are read when they are needed, so a change made before ComfyUI starts takes effect.
The pack changes one variable, in one place: while torch builds the fp8/int4 extensions, and
only when `ninja` isn't already on PATH, the pip `ninja` package's folder is put first on PATH;
the build's undo takes it off again. (prestartup_script.py runs before this package can be
imported and sets the MPS allocator watermarks itself.)
"""

import os


def get(name, default=None):
    """The variable's value, or default when it is unset."""
    return os.environ.get(name, default)


def prepend_path_temporarily(directory):
    """Put directory first on PATH and return a callable that takes it off again."""
    old = get("PATH")
    new = directory if not old else directory + os.pathsep + old
    os.environ["PATH"] = new

    def undo():
        if get("PATH") != new:
            return  # someone changed PATH since: their value stays
        if old is None:
            os.environ.pop("PATH", None)
        else:
            os.environ["PATH"] = old
    return undo
