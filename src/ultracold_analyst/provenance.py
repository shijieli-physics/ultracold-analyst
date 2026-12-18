"""Provenance records and data export for analysis results.

Exported numbers are written together with a JSON sidecar that records how
they were produced: application version and git commit, library versions,
analysis parameters, model constants, and the input files with size and
SHA-256.  Nothing here imports Qt, so exports can be produced and tested
without a GUI.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from . import __version__
from .atomic_io import atomic_write, atomic_write_text


_PACKAGE_DIR = Path(__file__).resolve().parent
_SOURCE_ROOT = _PACKAGE_DIR.parents[1] if _PACKAGE_DIR.parent.name == "src" else None


def _git_state():
    """Commit and dirty flag of a source checkout; ``None`` for installed copies."""

    if _SOURCE_ROOT is None or not (_SOURCE_ROOT / ".git").exists():
        return None
    try:
        commit = subprocess.run(
            ["git", "-C", str(_SOURCE_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(_SOURCE_ROOT), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return {"commit": commit, "uncommitted_changes": bool(dirty)}


def software_record():
    import scipy

    return {
        "application": "UltraCold Analyst",
        "version": __version__,
        "git": _git_state(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_manifest(directory, files, *, selected_counts=None):
    """Size, modification time and SHA-256 of every input file, in analysis order."""

    selected_counts = selected_counts or {}
    manifest = []
    for name in files:
        path = Path(directory) / name
        try:
            stat = path.stat()
        except FileNotFoundError:
            # An input may have moved since the analysis.
            manifest.append({"file": str(name), "missing": True})
            continue
        entry = {
            "file": str(name),
            "bytes": stat.st_size,
            "modified_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(timespec="seconds"),
            "sha256": sha256_file(path),
        }
        if name in selected_counts:
            entry["selected_events"] = int(selected_counts[name])
        manifest.append(entry)
    return manifest


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _sanitize(value):
    """JSON-safe copy: NumPy values become Python values, NaN/inf become null."""

    if isinstance(value, dict):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    if isinstance(value, np.ndarray):
        return _sanitize(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, document):
    text = json.dumps(_sanitize(document), indent=2, default=_json_default, allow_nan=False) + "\n"
    return atomic_write_text(path, text)


def write_csv_columns(path, columns, *, comment=None):
    """Write equal-length named columns; NaN is written as an empty field."""

    names = list(columns)
    arrays = [np.asarray(columns[name], dtype=np.float64) for name in names]
    if len({array.shape for array in arrays}) != 1 or arrays[0].ndim != 1:
        raise ValueError("CSV columns must be one-dimensional and of equal length")
    buffer = io.StringIO()
    if comment:
        for line in str(comment).splitlines():
            buffer.write(f"# {line}\n")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(names)
    for values in zip(*arrays):
        writer.writerow(["" if not np.isfinite(value) else repr(float(value)) for value in values])
    text = buffer.getvalue()
    return atomic_write_text(path, text)


def write_npz(path, arrays):
    def write(handle):
        np.savez(handle, **{key: np.asarray(value) for key, value in arrays.items()})
    return atomic_write(path, write)


def sidecar_path(data_path):
    data_path = Path(data_path)
    return data_path.with_name(data_path.stem + ".provenance.json")


def export_g2(path, *, x, g2, g2_error, G2, parameters, diagnostics, directory, files,
              selected_counts=None, extra_columns=None):
    """Write g2 columns to CSV and the complete provenance to a JSON sidecar."""

    columns = {"separation": x, "g2": g2, "g2_error": g2_error, "G2_counts": G2}
    columns.update(extra_columns or {})
    data_path = write_csv_columns(
        path, columns,
        comment=f"UltraCold Analyst {__version__} g2 export; provenance in {sidecar_path(path).name}",
    )
    document = {
        "kind": "g2",
        "data_file": data_path.name,
        "columns": {
            "separation": "pair separation along the selected axis (s for t, m for u/v); bin centre",
            "g2": "normalized g2 (empty where no mixed-shot coincidences)",
            "g2_error": "error estimate shown in the GUI",
            "G2_counts": "same-shot pair counts",
            **{name: "additional estimate" for name in (extra_columns or {})},
        },
        "parameters": parameters,
        "diagnostics": diagnostics,
        "input_directory": str(directory),
        "input_files": file_manifest(directory, files, selected_counts=selected_counts),
        "software": software_record(),
    }
    write_json(sidecar_path(data_path), document)
    return data_path


def export_xy(path, *, arrays, parameters, directory, files, fits=None, model_constants=None,
              summary=None):
    """Write normalized XY histograms to NPZ and the provenance to a JSON sidecar."""

    data_path = write_npz(path, arrays)
    document = {
        "kind": "xy",
        "data_file": data_path.name,
        "arrays": {key: list(np.shape(value)) for key, value in arrays.items()},
        "parameters": parameters,
        "summary": summary or {},
        "fits": fits or {},
        "model_constants": model_constants or {},
        "input_directory": str(directory),
        "input_files": file_manifest(directory, files),
        "software": software_record(),
    }
    write_json(sidecar_path(data_path), document)
    return data_path
