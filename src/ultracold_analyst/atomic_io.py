"""Crash-safe file replacement shared by every writer in the package."""

import os
from pathlib import Path
import tempfile


def atomic_write(path, write, *, suffix=".tmp"):
    """Call ``write(binary_handle)`` on a hidden sibling file, then replace ``path``.

    The sibling is fsynced before ``os.replace``, so readers see either the
    old file or the complete new one, never a partial write.  It is removed
    if writing fails.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb", dir=path.parent, prefix=f".{path.name}.", suffix=suffix, delete=False,
        ) as handle:
            temporary = Path(handle.name)
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def atomic_write_text(path, text):
    """Atomically replace ``path`` with UTF-8 ``text``."""

    return atomic_write(path, lambda handle: handle.write(text.encode("utf-8")))
