import datetime
import logging
import math
import os
import zlib
from dataclasses import dataclass
from contextlib import closing
from itertools import combinations
from pathlib import Path

import numpy as np

from .g2core1 import G2Calculator, histogram, pair_histograms_cells
from .batch_processing import check_cancelled, ordered_results, resolve_workers


logger = logging.getLogger(__name__)

POINT_CLOUD_MAX_POINTS = 100_000
GLOBAL_MIXING_TARGET_BYTES = 128 * 1024 * 1024
# Outer-loop events per kernel call; bounds cancellation and progress latency.
POOLED_CHUNK_EVENTS = 100_000
DENSE_CELLS_PER_AXIS = 2048


def _validate_range(name, values):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (2,) or not np.isfinite(values).all() or values[1] <= values[0]:
        raise ValueError(f"{name} must contain two finite, increasing endpoints")
    return values


def _prepare_event_array(events, source):
    """Return finite ``(t, x, y)`` events in stable non-decreasing time order."""
    events = np.asarray(events, dtype=np.float64)
    if events.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if events.ndim == 1:
        if events.shape[0] != 3:
            raise ValueError(f"{source} must contain event rows with three values (t, x, y)")
        events = events.reshape(1, 3)
    if events.ndim != 2 or events.shape[1] != 3:
        raise ValueError(f"{source} must have shape (N, 3) ordered as (t, x, y)")
    if not np.isfinite(events).all():
        raise ValueError(f"{source} contains non-finite event coordinates")
    if np.any(events[1:, 0] < events[:-1, 0]):
        events = events[np.argsort(events[:, 0], kind="stable")]
    return np.ascontiguousarray(events, dtype=np.float64)


def rotate_event_xy(events, rotation_deg):
    """Express reconstructed Cartesian ``(x, y)`` in rotated ``(u, v)`` axes.

    Positive ``rotation_deg`` turns the analysis ``u`` axis counter-clockwise
    from reconstructed ``x`` toward reconstructed ``y``.  The passive
    coordinate transform is therefore ``u = x cos(theta) + y sin(theta)`` and
    ``v = -x sin(theta) + y cos(theta)``.  Time and event order are unchanged.
    """

    rotation_deg = float(rotation_deg)
    if not np.isfinite(rotation_deg):
        raise ValueError("rotation_deg must be finite")
    events = np.asarray(events, dtype=np.float64)
    if events.ndim != 2 or events.shape[1] != 3:
        raise ValueError("events must have shape (N, 3) ordered as (t, x, y)")
    if rotation_deg == 0.0 or events.shape[0] == 0:
        return np.ascontiguousarray(events, dtype=np.float64)
    theta = np.deg2rad(rotation_deg)
    cos_theta, sin_theta = np.cos(theta), np.sin(theta)
    rotated = np.empty_like(events)
    rotated[:, 0] = events[:, 0]
    rotated[:, 1] = events[:, 1] * cos_theta + events[:, 2] * sin_theta
    rotated[:, 2] = -events[:, 1] * sin_theta + events[:, 2] * cos_theta
    return np.ascontiguousarray(rotated, dtype=np.float64)


def load_event_file(file, *, path, delimiter, order_list):
    """Read TXT or canonical t/x/y NumPy events, then apply shared validation."""
    event_path = Path(path) / file
    if event_path.suffix == ".npy":
        events = np.load(event_path, allow_pickle=False)
    elif event_path.suffix == ".txt":
        if event_path.stat().st_size == 0:
            events = np.empty((0, 3), dtype=np.float64)
        else:
            events = np.loadtxt(event_path, delimiter=delimiter,
                                usecols=order_list, dtype=np.float64)
    else:
        raise ValueError("Event files must be .txt or .npy")
    events = _prepare_event_array(events, file)
    return events


def pooled_pair_histograms(shots, delta, bins, cutoff, dim, *, cancelled=None, progress=None,
                           stage="G2 pairs"):
    """Same-shot and mixed-shot G2 counts of several shots in one pass.

    Returns ``(same, cross)`` with shape ``(len(shots), bins)``.  ``same[s]``
    equals ``G2Calculator.task(shots[s])`` and ``cross.sum(0) // 2`` equals the
    sum of ``task_2(a, b)`` over every ordered pair of different shots, bin by
    bin and exactly; ``cross[s]`` holds the mixed pairs involving shot ``s``.
    Candidates come from a (u, v) cell grid instead of every event in the time
    window, which removes almost all rejected spatial comparisons.
    """

    delta_t, delta_u, delta_v = (float(value) for value in delta)
    shots = [np.ascontiguousarray(shot, dtype=np.float64).reshape(-1, 3) for shot in shots]
    lengths = np.fromiter((len(shot) for shot in shots), dtype=np.int64, count=len(shots))
    same = np.zeros((len(shots), bins), dtype=np.int64)
    cross = np.zeros((len(shots), bins), dtype=np.int64)
    total = int(lengths.sum())
    if total == 0:
        return same, cross
    pool = np.concatenate(shots)
    labels = np.repeat(np.arange(len(shots), dtype=np.int64), lengths)
    time_order = np.argsort(pool[:, 0], kind="stable")
    pool = np.ascontiguousarray(pool[time_order])
    labels = np.ascontiguousarray(labels[time_order])

    cells = []
    for column, width in ((1, delta_u), (2, delta_v)):
        values = pool[:, column]
        low, span = float(values.min()), float(values.max() - values.min())
        # Cells slightly wider than the pair window guarantee every qualifying
        # partner lies in the 3 x 3 neighbouring cells despite rounding. At
        # most DENSE_CELLS_PER_AXIS cells per axis keep the dense grid small;
        # wider cells stay exact and only add rejected candidates.
        cell_width = max(width * (1.0 + 1e-6), span / DENSE_CELLS_PER_AXIS)
        cells.append(np.floor((values - low) / cell_width).astype(np.int64))
    cell_u, cell_v = cells
    n_cells_u, n_cells_v = int(cell_u.max()) + 1, int(cell_v.max()) + 1
    event_cell = np.ascontiguousarray(cell_u * n_cells_v + cell_v)
    by_cell = np.argsort(event_cell, kind="stable")  # keeps time order within a cell
    cell_txy = np.ascontiguousarray(pool[by_cell])
    cell_labels = np.ascontiguousarray(labels[by_cell])
    cell_starts = np.zeros(n_cells_u * n_cells_v + 1, dtype=np.int64)
    np.cumsum(np.bincount(event_cell, minlength=n_cells_u * n_cells_v), out=cell_starts[1:])
    cell_cursor = cell_starts[:-1].copy()

    if progress is not None:
        progress(stage, 0, total)
    for start in range(0, total, POOLED_CHUNK_EVENTS):
        check_cancelled(cancelled)
        stop = min(total, start + POOLED_CHUNK_EVENTS)
        pair_histograms_cells(
            pool, labels, event_cell, n_cells_v, cell_txy, cell_labels, cell_starts, cell_cursor,
            delta_t, delta_u, delta_v, int(bins), float(cutoff), int(dim), start, stop,
            same, cross,
        )
        if progress is not None:
            progress(stage, stop, total)
    return same, cross


def _pair_weight_sum(lengths, k, pairs=None):
    """Compensated 2 * sum over unordered shot pairs of (N_i N_j)^(k/2)."""

    lengths = np.asarray(lengths, dtype=np.float64)
    if pairs is None:
        rows = (np.power(lengths[i] * lengths[i + 1:], k / 2) for i in range(len(lengths)))
        return 2.0 * math.fsum(math.fsum(row) for row in rows)
    return 2.0 * math.fsum(float(np.power(lengths[i] * lengths[j], k / 2)) for i, j in pairs)


class EventCache:
    """Least-recently-used in-memory copy of parsed event files.

    Entries are keyed by absolute path, size, modification time and the TXT
    column order and delimiter, so an edited or replaced file is read again.
    Cached arrays are read-only; every consumer derives new arrays from them.
    """

    def __init__(self, max_bytes=1024 ** 3):
        from collections import OrderedDict
        import threading

        self.max_bytes = int(max_bytes)
        self._entries = OrderedDict()
        # G2 and XY may run at the same time in separate GUI worker threads.
        self._lock = threading.Lock()
        self.bytes = 0
        self.hits = self.misses = 0

    def _key(self, event_path, delimiter, order_list):
        stat = event_path.stat()
        return (str(event_path.resolve()), stat.st_size, stat.st_mtime_ns,
                tuple(order_list), delimiter if event_path.suffix == ".txt" else None)

    def load(self, file, *, path, delimiter, order_list):
        event_path = Path(path) / file
        key = self._key(event_path, delimiter, order_list)
        with self._lock:
            events = self._entries.get(key)
            if events is not None:
                self._entries.move_to_end(key)
                self.hits += 1
                return events
            self.misses += 1
        events = load_event_file(file, path=path, delimiter=delimiter, order_list=order_list)
        events.setflags(write=False)
        with self._lock:
            if events.nbytes <= self.max_bytes and key not in self._entries:
                self._entries[key] = events
                self.bytes += events.nbytes
                while self.bytes > self.max_bytes:
                    _key, evicted = self._entries.popitem(last=False)
                    self.bytes -= evicted.nbytes
        return events

    def clear(self):
        with self._lock:
            self._entries.clear()
            self.bytes = 0


EVENT_CACHE = EventCache()
# Cached runs stay in-process; above this much input the worker pool is faster
# than reusing parsed events.
CACHED_RUN_MAX_FILE_BYTES = 256 * 1024 ** 2


def _cached_run_fits(directory, files):
    total = sum((Path(directory) / file).stat().st_size for file in files)
    return total <= CACHED_RUN_MAX_FILE_BYTES


def _event_source(path, endwith):
    """Resolve one selected event file or the matching files in one folder."""

    selected = Path(path).expanduser()
    if selected.is_file():
        if not selected.name.endswith(endwith):
            raise ValueError(
                f"Selected event file must end with '{endwith}': {selected}"
            )
        return selected.parent, [selected.name]
    if not selected.is_dir():
        raise FileNotFoundError(f"Event-data file or directory does not exist: {selected}")

    source = selected
    files = sorted(
        item.name for item in source.iterdir()
        if item.is_file() and item.name.endswith(endwith)
    )
    return source, files


ORDER_COLUMNS = {'txy': [0, 1, 2], 'xyt': [2, 0, 1], 'tyx': [0, 2, 1], 'xty': [1, 0, 2],
                 'ytx': [1, 2, 0], 'yxt': [2, 1, 0]}


class _EventProcessor:
    """Input discovery, event loading and half-open t/u/v selection shared by G2 and XY."""

    def _init_selection(self, path, t_range, x_range, y_range, order, deli, endwith, rotation_deg):
        if endwith not in (".txt", ".npy"):
            raise ValueError("Event format must be .txt or .npy")
        self.input_path = os.fspath(path)
        selected_path = Path(path).expanduser()
        self.path = os.fspath(
            selected_path.parent if selected_path.is_file() else selected_path
        )
        self.deli = deli
        self.t_range = _validate_range("t_range", t_range)
        self.t_min, self.t_max = self.t_range
        self.x_range = _validate_range("u_range", x_range)
        self.y_range = _validate_range("v_range", y_range)
        self.rotation_deg = float(rotation_deg)
        if not np.isfinite(self.rotation_deg):
            raise ValueError("rotation_deg must be finite")
        self.order_dict = ORDER_COLUMNS
        self.order = order
        if order not in self.order_dict:
            raise ValueError(f"order must be one of {tuple(self.order_dict)}")
        self.order_list = self.order_dict[order]
        self.endwith = endwith

        # Diagnostics are attributes so the GUI return tuple remains unchanged.
        self.time_order_policy = "stable_sort_by_time"
        self.files_discovered = 0
        self.file_batches = []
        self.files_processed = 0

    def takeSize(self, file):
        return os.path.getsize(os.path.join(self.load_path, file))

    def _load_events(self, file):
        if getattr(self, "use_event_cache", False):
            return EVENT_CACHE.load(file, path=self.path, delimiter=self.deli, order_list=self.order_list)
        return load_event_file(
            file, path=self.path, delimiter=self.deli, order_list=self.order_list,
        )

    def _select_window(self, events):
        """Events inside the half-open t window and, after rotation, the u/v window."""

        start_idx = np.searchsorted(events[:, 0], self.t_min, side='left')
        end_idx = np.searchsorted(events[:, 0], self.t_max, side='left')
        txy = events[start_idx:end_idx]
        txy = rotate_event_xy(txy, self.rotation_deg)
        mask = ((self.x_range[0] <= txy[:, 1]) & (txy[:, 1] < self.x_range[1])
                & (self.y_range[0] <= txy[:, 2]) & (txy[:, 2] < self.y_range[1]))
        return np.ascontiguousarray(txy[mask], dtype=np.float64)

    def _discover_files(self):
        """Resolve the input and return its event files, largest first."""

        source, files = _event_source(self.input_path, self.endwith)
        self.load_path = os.fspath(source)
        self.path = self.load_path
        return sorted(files, key=self.takeSize, reverse=True)

    def _worker_count(self, files, batch_count, **limits):
        num_workers = resolve_workers(batch_count, **limits)
        if getattr(self, "use_event_cache", False) and _cached_run_fits(self.load_path, files):
            # Parsed events stay in this process's cache, so later runs with
            # other windows or ranges skip reading the files again.
            num_workers = 1
        logger.info("%d worker(s) for %d file(s)", num_workers, len(files))
        return num_workers


class G2Processor_t(_EventProcessor):
    def __init__(self, delta, path, bins, t_range, k, cutoff, dim, order='txy', deli=',',
                 endwith='.txt', x_range=(-0.04, 0.04), y_range=(-0.04, 0.04),
                 rotation_deg=0.0):
        self.delta = np.asarray(delta, dtype=np.float64)
        if self.delta.shape != (3,) or not np.isfinite(self.delta).all() or np.any(self.delta <= 0):
            raise ValueError("delta must contain finite positive (delta_t, delta_u, delta_v)")
        if not isinstance(bins, (int, np.integer)) or bins <= 0:
            raise ValueError("bins must be a positive integer")
        if dim not in (0, 1, 2):
            raise ValueError("dim must be 0 (t), 1 (u), or 2 (v)")
        if not np.isfinite(cutoff) or cutoff < 0:
            raise ValueError("cutoff must be finite and non-negative")
        if not np.isfinite(k) or k < 0:
            raise ValueError("k must be finite and non-negative")
        self._init_selection(path, t_range, x_range, y_range, order, deli, endwith, rotation_deg)

        self.delta_t, self.delta_x, self.delta_y = self.delta
        self.bins = int(bins)
        self.dim = dim
        self.hist_upper = self.delta[dim]
        self.k = float(k)
        self.cutoff = float(cutoff)
        self.mixed_pair_count = 0
        self.mixing_strategy = "batched"
        self.normalization_status = "not_run"
        self.normalization_factor = np.nan
        self.valid_mixed_bins = np.zeros(self.bins, dtype=bool)

    def _selected_events(self, file):
        return self._select_window(self._load_events(file))

    @staticmethod
    def _mixed_indices(file_count):
        if file_count < 2:
            return np.empty((0, 2), dtype=np.int64)
        forward = np.asarray(list(combinations(range(file_count), 2)), dtype=np.int64)
        return np.concatenate((forward, forward[:, ::-1]), axis=0)

    @staticmethod
    def _build_file_batches(files, group_size=10):
        """Partition every file once, avoiding a singleton mixed-shot batch."""
        if group_size < 2:
            raise ValueError("group_size must be at least two for a mixed-shot baseline")
        files = list(files)
        batches = [files[start:start + group_size] for start in range(0, len(files), group_size)]
        if len(batches) > 1 and len(batches[-1]) == 1:
            batches[-2].extend(batches.pop())
        return batches

    def task_batch(self, files):
        """Same-shot and all ordered mixed-shot counts of one batch in one pooled pass.

        Returns (same-shot sum, mixed sum, file lengths, mixed weight, per-file
        same counts, per-file mixed counts); the last is used by the jackknife
        error estimate. Counts equal the pairwise oracle in
        ``tests/g2_reference.py`` exactly.
        """

        shots = [self._selected_events(file) for file in files]
        same, cross = pooled_pair_histograms(shots, self.delta, self.bins, self.cutoff, self.dim)
        file_length = [len(shot) for shot in shots]
        # Same expression and summation order as the pairwise implementation,
        # so the batch normalization is bit-identical to it.
        indexs = self._mixed_indices(len(files))
        if indexs.shape[0]:
            lengths = np.asarray(file_length, dtype=np.float64)
            pairs_length = float(np.sum(np.power(lengths[indexs[:, 0]] * lengths[indexs[:, 1]], self.k / 2)))
        else:
            pairs_length = 0.0
        return (same.sum(axis=0), cross.sum(axis=0) // 2, file_length, pairs_length,
                list(same), list(cross))

    def _global_mixed_baseline(self, files, lengths, *, progress=None, cancelled=None):
        """Count the identical ordered shot pairs using two bounded event blocks.

        Normal batch results already contain all same-shot counts. Only the
        mixed denominator is recalculated here. When every selected event fits
        the working-memory budget, each file is read once and all shots are
        counted in one pooled pass, which also yields per-file mixed counts.
        Otherwise a block holds at most 32 shots and aims for half the budget;
        an individual oversized shot can exceed that target. Returns
        ``(mixed_counts, pair_weight, per_file_mixed_or_None)``. Raw and
        reconstructed files are read only.
        """
        event_bytes_total = int(np.sum(np.asarray(lengths, dtype=np.int64))) * 3 * np.dtype(np.float64).itemsize
        if event_bytes_total <= GLOBAL_MIXING_TARGET_BYTES:
            shots = []
            for index, file in enumerate(files):
                check_cancelled(cancelled)
                selected = self._selected_events(file)
                if len(selected) != lengths[index]:
                    raise ValueError(f"Selected event count changed during G2: {file}")
                shots.append(selected)
            self.global_peak_selected_bytes = event_bytes_total
            _same, cross = pooled_pair_histograms(
                shots, self.delta, self.bins, self.cutoff, self.dim,
                cancelled=cancelled, progress=progress, stage="Global mixed shot pairs",
            )
            return cross.sum(axis=0) // 2, _pair_weight_sum(lengths, self.k), list(cross)
        blocks, block, size = [], [], 0
        for index, length in enumerate(lengths):
            event_bytes = int(length) * 3 * np.dtype(np.float64).itemsize
            if block and (len(block) == 32 or size + event_bytes > GLOBAL_MIXING_TARGET_BYTES // 2):
                blocks.append(block)
                block, size = [], 0
            block.append(index)
            size += event_bytes
        if block:
            blocks.append(block)
        pairs_g = np.zeros(self.bins, dtype=np.int64)
        calculator = G2Calculator(self.delta, self.bins, self.cutoff, self.dim, pairs_g)
        total = len(files) * (len(files) - 1)
        completed = 0
        pairs_length = correction = 0.0
        self.global_peak_selected_bytes = 0
        if progress is not None:
            progress("Global mixed shot pairs", 0, total)

        def load(indices):
            events = []
            for index in indices:
                check_cancelled(cancelled)
                selected = self._selected_events(files[index])
                if len(selected) != lengths[index]:
                    raise ValueError(f"Selected event count changed during G2: {files[index]}")
                events.append(selected)
            return events

        for block_index, left_indices in enumerate(blocks):
            left = load(left_indices)
            for right_indices in blocks[block_index:]:
                check_cancelled(cancelled)
                same_block = right_indices is left_indices
                right = left if same_block else load(right_indices)
                workspace = sum(a.nbytes for a in left)
                if not same_block:
                    workspace += sum(a.nbytes for a in right)
                self.global_peak_selected_bytes = max(self.global_peak_selected_bytes, workspace)
                weights = []
                for i, first in enumerate(left_indices):
                    for j, second in enumerate(right_indices):
                        if same_block and j <= i:
                            continue
                        check_cancelled(cancelled)
                        if len(left[i]) and len(right[j]):
                            calculator.task_2(left[i], right[j])
                            calculator.task_2(right[j], left[i])
                        weights.append(float(np.power(
                            np.float64(lengths[first]) * np.float64(lengths[second]), self.k / 2,
                        )))
                        completed += 2
                # Compensated accumulation keeps normalization independent of
                # the block partition to floating-point precision.
                value = 2.0 * math.fsum(weights) - correction
                updated = pairs_length + value
                correction = (updated - pairs_length) - value
                pairs_length = updated
                if progress is not None:
                    progress("Global mixed shot pairs", completed, total)
                del right
            del left
        return pairs_g, pairs_length, None

    def run(self, *, progress=None, cancelled=None):
        files = self._discover_files()
        if len(files) < 2:
            raise ValueError("At least two event files are required to form a mixed-shot G2 baseline")
        batches = self._build_file_batches(files)
        if any(len(batch) < 2 for batch in batches):
            raise ValueError("No scientifically valid mixed-shot baseline can be formed for a singleton batch")

        self.files_discovered = len(files)
        self.file_batches = [tuple(batch) for batch in batches]
        self.mixed_pair_count = sum(len(batch) * (len(batch) - 1) for batch in batches)
        # One ten-file batch is already a substantial task, so only a single
        # batch runs in-process; the operator-set limit leaves desktop headroom.
        num_workers = self._worker_count(files, len(batches), small_job_tasks=1)
        start_t = datetime.datetime.now()
        results = ordered_results(
            self.task_batch, batches, num_workers, progress=progress,
            cancelled=cancelled, stage="G2 files",
            weights=[len(batch) for batch in batches],
        )

        pairs = np.zeros(self.bins, dtype=np.int64)
        pairs_g = np.zeros(self.bins, dtype=np.int64)
        file_length = []
        pairs_length = 0.0
        pairs_div = []
        cross_div = []
        with closing(results):
            for result in results:
                pairs += result[0]
                pairs_g += result[1]
                file_length.extend(result[2])
                pairs_length += result[3]
                pairs_div.extend(result[4])
                cross_div.extend(result[5])
        mixing_groups = [tuple(range(start, start + len(batch)))
                         for start, batch in zip(np.cumsum([0] + [len(b) for b in batches[:-1]]), batches)]

        # Sparse data can contain no coincidences when shots are mixed only
        # inside ten-file worker batches.  In that case, repeat the reduction
        # once with every accepted shot in the same mixing pool.  This changes
        # neither the event cuts nor the same-shot observable; it only uses the
        # complete set of distinct-shot combinations for the denominator.
        if pairs_length <= 0 or not np.isfinite(pairs_length) or not np.any(pairs_g > 0):
            pairs_g, pairs_length, cross_div = self._global_mixed_baseline(
                files, file_length, progress=progress, cancelled=cancelled,
            )
            mixing_groups = [tuple(range(len(files)))]
            self.file_batches = [tuple(files)]
            self.mixed_pair_count = len(files) * (len(files) - 1)
            self.mixing_strategy = "global_fallback"
            logger.info("Mixed-shot baseline: using all accepted shot pairs (global fallback)")
        self.files_processed = len(file_length)
        # Batches partition ``files`` in order, so this pairs each file with
        # its own selected-event count (used for provenance export).
        self.files = list(files)
        self.selected_event_counts = dict(zip(files, (int(n) for n in file_length)))
        if self.files_processed != self.files_discovered:
            raise RuntimeError("G2 batching did not process every discovered event file exactly once")

        file_length_float = np.asarray(file_length, dtype=np.float64)
        file_length_power = np.power(file_length_float, self.k)
        same_shot_weight = float(file_length_power.sum())
        if same_shot_weight <= 0 or not np.isfinite(same_shot_weight):
            raise ValueError("Same-shot normalization is undefined because no accepted event weight is available")
        if pairs_length <= 0 or not np.isfinite(pairs_length) or not np.any(pairs_g > 0):
            self.normalization_factor = np.nan
            self.valid_mixed_bins = np.zeros(self.bins, dtype=bool)
            self.normalization_status = "undefined_no_mixed_coincidences"
            elapsed_sec = (datetime.datetime.now() - start_t).total_seconds()
            logger.warning("Normalized g2 is undefined because no mixed-shot coincidences were found; "
                           "raw G2 is still plotted.")
            logger.info("Duration: %.2f s", elapsed_sec)
            xedges = np.linspace(0, self.hist_upper, self.bins + 1) + self.hist_upper / self.bins / 2
            undefined = np.full(self.bins, np.nan, dtype=np.float64)
            self.g2_error_jackknife = undefined.copy()
            return xedges[:-1], undefined.copy(), undefined, pairs

        normalization = pairs_length / same_shot_weight
        valid_mixed_bins = pairs_g > 0
        y = np.full(self.bins, np.nan, dtype=np.float64)
        y[valid_mixed_bins] = pairs[valid_mixed_bins] / pairs_g[valid_mixed_bins] * normalization
        normalized_file_weight = file_length_power * (len(files) / same_shot_weight)
        inverse_weight = np.zeros_like(normalized_file_weight)
        nonzero_weight = normalized_file_weight != 0
        inverse_weight[nonzero_weight] = 1 / normalized_file_weight[nonzero_weight]
        pairs_power = inverse_weight.reshape(-1, 1) * np.asarray(pairs_div, dtype=np.float64)
        error_G = np.std(pairs_power, axis=0)
        error_g = np.full(self.bins, np.nan, dtype=np.float64)
        error_g[valid_mixed_bins] = (error_G[valid_mixed_bins] / pairs_g[valid_mixed_bins]
                                     * np.sqrt(len(files)) * normalization)

        self.g2_error_jackknife = self._jackknife_error(
            pairs, pairs_g, pairs_div, cross_div, file_length, file_length_power,
            pairs_length, same_shot_weight, mixing_groups,
        )
        self.normalization_factor = normalization
        self.valid_mixed_bins = valid_mixed_bins
        self.normalization_status = "defined"
        elapsed_sec = (datetime.datetime.now() - start_t).total_seconds()
        logger.info("Duration: %.2f s", elapsed_sec)
        xedges = np.linspace(0, self.hist_upper, self.bins + 1) + self.hist_upper / self.bins / 2
        return xedges[:-1], y, error_g, pairs

    def _jackknife_error(self, pairs, pairs_g, pairs_div, cross_div, lengths, weights,
                         pairs_length, same_shot_weight, groups):
        """Leave-one-shot-out jackknife standard error of normalized g2.

        Removing shot i drops its same-shot counts, every mixed pair involving
        it, its same-shot weight and its mixed-pair weights within its mixing
        group, then recomputes g2 with the unchanged estimator. The spread of
        these M estimates includes the fluctuation of the mixed denominator,
        which the per-shot numerator error ignores. Bins where any
        leave-one-out estimate is undefined are NaN, as is the whole estimate
        when per-shot mixed counts were not retained (blocked global mixing).
        """

        count = len(lengths)
        undefined = np.full(self.bins, np.nan, dtype=np.float64)
        if cross_div is None or count < 3:
            return undefined
        lengths = np.asarray(lengths, dtype=np.float64)
        same = np.asarray(pairs_div, dtype=np.float64)
        cross = np.asarray(cross_div, dtype=np.float64)
        estimates = np.empty((count, self.bins), dtype=np.float64)
        for group in groups:
            members = np.asarray(group, dtype=np.int64)
            for shot in members:
                others = members[members != shot]
                removed_weight = 2.0 * math.fsum(
                    np.power(lengths[shot] * lengths[others], self.k / 2)
                ) if others.size else 0.0
                numerator = pairs - same[shot]
                denominator = pairs_g - cross[shot]
                weight = (pairs_length - removed_weight) / (same_shot_weight - weights[shot])
                with np.errstate(divide="ignore", invalid="ignore"):
                    estimates[shot] = np.where(denominator > 0, numerator / denominator * weight, np.nan)
        mean = estimates.mean(axis=0)
        return np.sqrt((count - 1) / count * np.sum((estimates - mean) ** 2, axis=0))

    @property
    def diagnostics(self):
        """Compact run provenance without changing the legacy return tuple."""

        return {
            "time_order_policy": self.time_order_policy,
            "files_discovered": self.files_discovered,
            "files_processed": self.files_processed,
            "batch_sizes": [len(batch) for batch in self.file_batches],
            "mixed_pair_count": self.mixed_pair_count,
            "mixing_strategy": self.mixing_strategy,
            "normalization_status": self.normalization_status,
            "normalization_factor": self.normalization_factor,
            "valid_mixed_bins": int(np.count_nonzero(self.valid_mixed_bins)),
            "rotation_deg": self.rotation_deg,
            "spatial_coordinates": "u_v_rotated_from_reconstructed_x_y",
        }


@dataclass(frozen=True)
class XYSnapshot:
    """One authoritative normalized view of one or more accepted shots."""

    hist_2d: np.ndarray
    x_edges: np.ndarray
    y_edges: np.ndarray
    hist_t: np.ndarray
    t_edges: np.ndarray
    lens_std: float
    hist_tx: np.ndarray
    hist_ty: np.ndarray
    files_processed: int
    accepted_file_count: int
    accepted_event_count: int
    rotation_deg: float = 0.0
    point_cloud_tuv: np.ndarray | None = None
    source_file: str = ""

    def legacy_tuple(self):
        return (
            self.hist_2d, self.x_edges, self.y_edges, self.hist_t,
            self.t_edges, self.lens_std,
        )


class XYProcessor_t(_EventProcessor):
    def __init__(self, path, t_range, x_range, y_range, bins, bins_t, order='txy', deli=',',
                 endwith='.txt', trig=0, rotation_deg=0.0):
        bins = np.asarray(bins)
        if bins.shape != (2,) or not np.issubdtype(bins.dtype, np.integer) or np.any(bins <= 0):
            raise ValueError("bins must contain two positive integers (bins_x, bins_y)")
        if not isinstance(bins_t, (int, np.integer)) or bins_t <= 0:
            raise ValueError("bins_t must be a positive integer")
        if not np.isfinite(trig):
            raise ValueError("trig must be finite")
        self._init_selection(path, t_range, x_range, y_range, order, deli, endwith, rotation_deg)

        self.bins = np.asarray(bins, dtype=np.int64)
        self.bins_t = int(bins_t)
        self.trig = float(trig)
        self.accepted_file_count = 0
        self.accepted_event_count = 0
        self.point_cloud_tuv = np.empty((0, 3), dtype=np.float32)

    def histogram_events(
        self, events, *, source="in-memory reconstruction", return_selected=False
    ):
        """Histogram one reconstructed shot without requiring a temporary file."""

        events = _prepare_event_array(events, source)
        hist_2d = np.zeros(tuple(self.bins), dtype=np.int64)
        hist_t = np.zeros(self.bins_t, dtype=np.int64)
        bins_x, bins_y = int(self.bins[0]), int(self.bins[1])
        txy = self._select_window(events)
        histogram(txy, hist_2d, hist_t, self.bins_t, bins_x, bins_y,
                  self.t_range, self.x_range, self.y_range)
        # The selected events already obey half-open t/u/v bounds. Use the
        # same linspace/searchsorted edge convention as numpy.histogram2d,
        # sharing the time-bin lookup between the two joint projections.
        t_index = np.searchsorted(np.linspace(*self.t_range, self.bins_t + 1), txy[:, 0], side="right") - 1
        x_index = np.searchsorted(np.linspace(*self.x_range, bins_x + 1), txy[:, 1], side="right") - 1
        y_index = np.searchsorted(np.linspace(*self.y_range, bins_y + 1), txy[:, 2], side="right") - 1
        hist_tx = np.bincount(t_index * bins_x + x_index, minlength=self.bins_t * bins_x).reshape(self.bins_t, bins_x)
        hist_ty = np.bincount(t_index * bins_y + y_index, minlength=self.bins_t * bins_y).reshape(self.bins_t, bins_y)
        result = (hist_2d, hist_t, hist_tx, hist_ty)
        return result + (txy,) if return_selected else result

    @staticmethod
    def _sample_point_cloud(events_tuv, source, max_points=POINT_CLOUD_MAX_POINTS):
        """Return deterministic random priorities and a bounded uniform sample."""

        events_tuv = np.asarray(events_tuv, dtype=np.float64)
        if events_tuv.size == 0:
            return (
                np.empty((0, 3), dtype=np.float32),
                np.empty(0, dtype=np.float64),
            )
        seed = zlib.crc32(str(source).encode("utf-8")) & 0xFFFFFFFF
        priorities = np.random.default_rng(seed).random(events_tuv.shape[0])
        if events_tuv.shape[0] > max_points:
            keep = np.argpartition(priorities, max_points - 1)[:max_points]
            events_tuv = events_tuv[keep]
            priorities = priorities[keep]
        return np.asarray(events_tuv, dtype=np.float32), priorities

    @staticmethod
    def _merge_point_cloud_samples(
        current_points, current_priorities, new_points, new_priorities,
        max_points=POINT_CLOUD_MAX_POINTS,
    ):
        """Merge independent priority samples into one global uniform sample."""

        points = np.concatenate((current_points, new_points), axis=0)
        priorities = np.concatenate((current_priorities, new_priorities))
        if points.shape[0] > max_points:
            keep = np.argpartition(priorities, max_points - 1)[:max_points]
            points = points[keep]
            priorities = priorities[keep]
        return points, priorities

    def task0(self, files):
        hist_2d = np.zeros(tuple(self.bins), dtype=np.int64)
        hist_t = np.zeros(self.bins_t, dtype=np.int64)
        hist_tx = np.zeros((self.bins_t, int(self.bins[0])), dtype=np.int64)
        hist_ty = np.zeros((self.bins_t, int(self.bins[1])), dtype=np.int64)
        point_cloud = np.empty((0, 3), dtype=np.float32)
        point_priorities = np.empty(0, dtype=np.float64)
        for file in files:
            events = self._load_events(file)
            file_hist_2d, file_hist_t, file_hist_tx, file_hist_ty, selected = self.histogram_events(
                events, source=file, return_selected=True,
            )
            hist_2d += file_hist_2d
            hist_t += file_hist_t
            hist_tx += file_hist_tx
            hist_ty += file_hist_ty
            sample, priorities = self._sample_point_cloud(selected, file)
            point_cloud, point_priorities = self._merge_point_cloud_samples(
                point_cloud, point_priorities, sample, priorities
            )
        return hist_2d, hist_t, hist_tx, hist_ty, point_cloud, point_priorities

    def _bin_geometry(self):
        xedges = np.linspace(self.x_range[0], self.x_range[1], int(self.bins[0]) + 1)
        yedges = np.linspace(self.y_range[0], self.y_range[1], int(self.bins[1]) + 1)
        tedges = np.linspace(self.t_min, self.t_max, self.bins_t + 1)
        binsize_x_mm = (self.x_range[1] - self.x_range[0]) * 1000 / self.bins[0]
        binsize_y_mm = (self.y_range[1] - self.y_range[0]) * 1000 / self.bins[1]
        binsize_t_ms = (self.t_range[1] - self.t_range[0]) * 1000 / self.bins_t
        return xedges, yedges, tedges, binsize_x_mm, binsize_y_mm, binsize_t_ms

    def accepts_histogram(self, hist_t):
        """Apply the legacy per-shot trigger to an unnormalized TOF histogram."""

        binsize_t_ms = self._bin_geometry()[-1]
        return bool(hist_t.max() / binsize_t_ms > self.trig)

    def normalized_snapshot(self, hist_2d, hist_t, hist_tx, hist_ty, accepted_lens,
                            *, files_processed, point_cloud_tuv=None,
                            source_file=""):
        """Normalize accumulated integer counts with the established shot denominator."""

        accepted_lens = np.asarray(accepted_lens, dtype=np.int64)
        if accepted_lens.size == 0:
            raise ValueError("No event files passed trig; XY density normalization is undefined")
        xedges, yedges, tedges, binsize_x_mm, binsize_y_mm, binsize_t_ms = self._bin_geometry()
        accepted_file_count = int(accepted_lens.size)
        accepted_event_count = int(np.asarray(hist_t, dtype=np.int64).sum())
        mean_events = math.fsum(int(value) for value in accepted_lens) / accepted_file_count
        lens_variance = math.fsum(
            (int(value) - mean_events) ** 2 for value in accepted_lens
        ) / accepted_file_count
        return XYSnapshot(
            hist_2d=np.asarray(hist_2d, dtype=np.float64) / (
                accepted_file_count * binsize_x_mm * binsize_y_mm
                * (self.t_range[1] - self.t_range[0]) * 1000
            ),
            x_edges=xedges,
            y_edges=yedges,
            hist_t=np.asarray(hist_t, dtype=np.float64) / (accepted_file_count * binsize_t_ms),
            t_edges=tedges,
            lens_std=math.sqrt(lens_variance),
            hist_tx=np.asarray(hist_tx, dtype=np.float64) / (
                accepted_file_count * binsize_t_ms * binsize_x_mm
            ),
            hist_ty=np.asarray(hist_ty, dtype=np.float64) / (
                accepted_file_count * binsize_t_ms * binsize_y_mm
            ),
            files_processed=int(files_processed),
            accepted_file_count=accepted_file_count,
            accepted_event_count=accepted_event_count,
            rotation_deg=self.rotation_deg,
            point_cloud_tuv=point_cloud_tuv,
            source_file=str(source_file),
        )

    def run(self, *, progress=None, cancelled=None):
        group_size = 1
        files = self._discover_files()
        if not files:
            raise ValueError("No event files matching the requested suffix were found")
        batches = [files[start:start + group_size] for start in range(0, len(files), group_size)]
        self.files_discovered = len(files)
        self.file_batches = [tuple(batch) for batch in batches]
        num_workers = self._worker_count(files, len(batches))
        start_t = datetime.datetime.now()
        hist_2d = np.zeros(tuple(self.bins), dtype=np.int64)
        hist_t = np.zeros(self.bins_t, dtype=np.int64)
        hist_tx = np.zeros((self.bins_t, int(self.bins[0])), dtype=np.int64)
        hist_ty = np.zeros((self.bins_t, int(self.bins[1])), dtype=np.int64)
        accepted_lens = []
        point_cloud = np.empty((0, 3), dtype=np.float32)
        point_priorities = np.empty(0, dtype=np.float64)

        accepted_files = []
        with closing(ordered_results(
            self.task0, batches, num_workers, progress=progress,
            cancelled=cancelled, stage="XY files",
        )) as results:
            for batch, result in zip(batches, results):
                (result_hist_2d, result_hist_t, result_hist_tx, result_hist_ty,
                 result_points, result_priorities) = result
                if self.accepts_histogram(result_hist_t):
                    accepted_files.extend(batch)
                    hist_2d += result_hist_2d
                    hist_t += result_hist_t
                    hist_tx += result_hist_tx
                    hist_ty += result_hist_ty
                    accepted_lens.append(int(result_hist_t.sum()))
                    point_cloud, point_priorities = self._merge_point_cloud_samples(
                        point_cloud, point_priorities,
                        result_points, result_priorities,
                    )
        self.files_processed = len(files)
        self.files = list(files)
        self.accepted_files = accepted_files
        self.accepted_file_count = len(accepted_lens)
        self.accepted_event_count = int(hist_t.sum())
        self.point_cloud_tuv = point_cloud
        snapshot = self.normalized_snapshot(
            hist_2d, hist_t, hist_tx, hist_ty, accepted_lens,
            files_processed=self.files_processed,
            point_cloud_tuv=self.point_cloud_tuv,
        )
        self.hist_tx = snapshot.hist_tx
        self.hist_ty = snapshot.hist_ty

        elapsed_sec = (datetime.datetime.now() - start_t).total_seconds()
        logger.info("Duration: %.2f s", elapsed_sec)
        return snapshot.legacy_tuple()

    @property
    def diagnostics(self):
        """Compact run provenance without changing the legacy return tuple."""

        return {
            "time_order_policy": self.time_order_policy,
            "files_discovered": self.files_discovered,
            "files_processed": self.files_processed,
            "accepted_file_count": self.accepted_file_count,
            "accepted_event_count": self.accepted_event_count,
            "point_cloud_sample_count": int(self.point_cloud_tuv.shape[0]),
            "rotation_deg": self.rotation_deg,
            "spatial_coordinates": "u_v_rotated_from_reconstructed_x_y",
        }
