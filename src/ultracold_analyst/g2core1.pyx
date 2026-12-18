# cython: language_level = 3
# cython: boundscheck = False
# cython: wraparound = False
# cython: cdivision = True

from libcpp.vector cimport vector
cimport numpy as cnp
from libc.math cimport isfinite


cdef class G2Calculator:
    cdef:
        double[:] delta
        double delta_t, delta_x, delta_y, cut_off
        int bins, dim
        double bin_width_inv
        cnp.int64_t[:] hist_G

    def __init__(self, double[:] delta, int bins, double cut_off, int dim,
                 cnp.ndarray[cnp.int64_t, ndim=1] hist_G):
        """Create a one-dimensional G2 pair counter.

        Event arrays supplied to :meth:`task` and :meth:`task_2` must have
        columns ``(t, spatial_1, spatial_2)`` in non-decreasing time order.
        UltraColdAnalyst supplies rotated ``(t, u, v)`` coordinates; the
        high-level processors establish the frame and ordering before this loop.
        """
        if delta.shape[0] != 3:
            raise ValueError("delta must contain exactly (delta_t, delta_spatial_1, delta_spatial_2)")
        if bins <= 0:
            raise ValueError("bins must be a positive integer")
        if dim < 0 or dim > 2:
            raise ValueError("dim must be 0 (t), 1 (x), or 2 (y)")
        if (not isfinite(delta[0]) or not isfinite(delta[1]) or not isfinite(delta[2])
                or delta[0] <= 0 or delta[1] <= 0 or delta[2] <= 0):
            raise ValueError("all delta values must be finite and positive")
        if not isfinite(cut_off) or cut_off < 0:
            raise ValueError("cut_off must be finite and non-negative")
        if hist_G.shape[0] != bins:
            raise ValueError("hist_G length must match bins")

        self.delta = delta
        self.delta_t = delta[0]
        self.delta_x = delta[1]
        self.delta_y = delta[2]
        self.bins = bins
        self.cut_off = cut_off
        self.dim = dim
        self.bin_width_inv = bins / delta[dim]
        self.hist_G = hist_G

    cdef void _validate_events(self, cnp.ndarray[cnp.float64_t, ndim=2] txy,
                               str label) except *:
        cdef int n
        if txy.shape[1] != 3:
            raise ValueError(f"{label} must have exactly three columns ordered as (t, spatial_1, spatial_2)")
        for n in range(txy.shape[0]):
            if (not isfinite(txy[n, 0]) or not isfinite(txy[n, 1])
                    or not isfinite(txy[n, 2])):
                raise ValueError(f"{label} contains non-finite event coordinates")
            if n > 0 and txy[n, 0] < txy[n - 1, 0]:
                raise ValueError(f"{label} must be sorted in non-decreasing time order")

    def task(self, cnp.ndarray[cnp.float64_t, ndim=2] txy1):
        cdef:
            int tmin = 0, tmax = 1, length, i, n, index, end
            double cut_off_plus_txy1, delta_t_plus_txy1, txy1_n_0, txy1_n_1, txy1_n_2
            vector[cnp.int64_t] hist = vector[cnp.int64_t](self.bins, 0)

        self._validate_events(txy1, "txy1")
        with nogil:
            length = txy1.shape[0]
            end = length
            if length > 0:
                for n in range(length):
                    txy1_n_0 = txy1[n, 0]
                    txy1_n_1 = txy1[n, 1]
                    txy1_n_2 = txy1[n, 2]
                    cut_off_plus_txy1 = txy1_n_0 + self.cut_off
                    delta_t_plus_txy1 = txy1_n_0 + self.delta_t
                    while tmin < end and txy1[tmin, 0] < cut_off_plus_txy1:
                        tmin += 1
                    while tmax < end and txy1[tmax, 0] < delta_t_plus_txy1:
                        tmax += 1
                    for i in range(tmin, tmax):
                        if (abs(txy1[i, 1] - txy1_n_1) <= self.delta_x
                                and abs(txy1[i, 2] - txy1_n_2) <= self.delta_y
                                and txy1[i, 0] > cut_off_plus_txy1):
                            index = <int>(abs(txy1[i, self.dim] - txy1[n, self.dim])
                                           * self.bin_width_inv)
                            if 0 <= index < self.bins:
                                hist[index] += 1
        return hist

    def task_2(self, cnp.ndarray[cnp.float64_t, ndim=2] txy1,
               cnp.ndarray[cnp.float64_t, ndim=2] txy2):
        cdef:
            int length_txy2 = txy2.shape[0]
            int length_txy1 = txy1.shape[0]
            int tmin = 0, tmax = 0, i, n, index
            double cut_off_plus_txy1, delta_t_plus_txy1, txy1_n_0, txy1_n_1, txy1_n_2
            int end2 = length_txy2

        self._validate_events(txy1, "txy1")
        self._validate_events(txy2, "txy2")
        with nogil:
            if length_txy2 > 0 and length_txy1 > 0:
                for n in range(length_txy1):
                    txy1_n_0 = txy1[n, 0]
                    txy1_n_1 = txy1[n, 1]
                    txy1_n_2 = txy1[n, 2]
                    cut_off_plus_txy1 = txy1_n_0 + self.cut_off
                    delta_t_plus_txy1 = txy1_n_0 + self.delta_t
                    while tmin < end2 and txy2[tmin, 0] < cut_off_plus_txy1:
                        tmin += 1
                    while tmax < end2 and txy2[tmax, 0] < delta_t_plus_txy1:
                        tmax += 1
                    for i in range(tmin, tmax):
                        if (abs(txy2[i, 1] - txy1_n_1) <= self.delta_x
                                and abs(txy2[i, 2] - txy1_n_2) <= self.delta_y
                                and txy2[i, 0] > cut_off_plus_txy1):
                            index = <int>(abs(txy2[i, self.dim] - txy1[n, self.dim])
                                           * self.bin_width_inv)
                            if 0 <= index < self.bins:
                                self.hist_G[index] += 1


cdef void _validate_histogram_inputs(int bins_x, int bins_y, int bins_t,
                                     double[:] delta_t, double[:] delta_x,
                                     double[:] delta_y) except *:
    if bins_x <= 0 or bins_y <= 0 or bins_t <= 0:
        raise ValueError("histogram bin counts must be positive")
    if delta_t.shape[0] != 2 or delta_x.shape[0] != 2 or delta_y.shape[0] != 2:
        raise ValueError("histogram ranges must each contain exactly two endpoints")
    if (not isfinite(delta_t[0]) or not isfinite(delta_t[1])
            or not isfinite(delta_x[0]) or not isfinite(delta_x[1])
            or not isfinite(delta_y[0]) or not isfinite(delta_y[1])):
        raise ValueError("histogram ranges must be finite")
    if delta_t[1] <= delta_t[0] or delta_x[1] <= delta_x[0] or delta_y[1] <= delta_y[0]:
        raise ValueError("histogram range maxima must be greater than minima")


cpdef void histogram(double[:, ::1] txy, cnp.int64_t[:, ::1] hist_2d,
                     cnp.int64_t[:] hist_t, int bins_t, int bins_x, int bins_y,
                     double[:] delta_t, double[:] delta_x, double[:] delta_y):
    cdef:
        double bin_width_inv_t
        double bin_width_inv_x
        double bin_width_inv_y
        int index_x, index_y, index_t, length = txy.shape[0], n
    _validate_histogram_inputs(bins_x, bins_y, bins_t, delta_t, delta_x, delta_y)
    if txy.shape[1] != 3:
        raise ValueError("events must have exactly three columns ordered as (t, spatial_1, spatial_2)")
    if hist_2d.shape[0] != bins_x or hist_2d.shape[1] != bins_y or hist_t.shape[0] != bins_t:
        raise ValueError("histogram shapes must match their supplied bin counts")
    bin_width_inv_t = bins_t / (delta_t[1] - delta_t[0])
    bin_width_inv_x = bins_x / (delta_x[1] - delta_x[0])
    bin_width_inv_y = bins_y / (delta_y[1] - delta_y[0])
    with nogil:
        for n in range(length):
            index_t = <int>((txy[n, 0] - delta_t[0]) * bin_width_inv_t)
            if 0 <= index_t < bins_t:
                hist_t[index_t] += 1
                index_x = <int>((txy[n, 1] - delta_x[0]) * bin_width_inv_x)
                index_y = <int>((txy[n, 2] - delta_y[0]) * bin_width_inv_y)
                if 0 <= index_x < bins_x and 0 <= index_y < bins_y:
                    hist_2d[index_x, index_y] += 1


def pair_histograms_cells(const double[:, ::1] txy, const cnp.int64_t[::1] labels,
                          const cnp.int64_t[::1] event_cell, cnp.int64_t n_cells_v,
                          const double[:, ::1] cell_txy, const cnp.int64_t[::1] cell_labels,
                          const cnp.int64_t[::1] cell_starts, cnp.int64_t[::1] cell_cursor,
                          double delta_t, double delta_u, double delta_v, int bins,
                          double cut_off, int dim, Py_ssize_t start, Py_ssize_t stop,
                          cnp.int64_t[:, ::1] same, cnp.int64_t[:, ::1] cross):
    """Accumulate G2 pair counts for events ``start:stop`` of a pooled shot set.

    ``txy``/``labels``/``event_cell`` list the pooled (t, u, v) rows, their shot
    and their dense (u, v) cell in non-decreasing time order. ``cell_txy`` and
    ``cell_labels`` hold the same rows grouped by cell (time-ordered within a
    cell), with cell c occupying ``cell_starts[c]:cell_starts[c + 1]``.

    Each unordered pair is counted once, from its earlier event n, exactly when
    G2Calculator.task/task_2 would count it: t_n + cut_off < t_i < t_n + delta_t,
    |u_i - u_n| <= delta_u and |v_i - v_n| <= delta_v, binned by
    |Δ dim| * bins / delta[dim]. Cells are at least as wide as the u/v windows,
    so partners lie in the 3 x 3 neighbouring cells. ``cell_cursor[c]`` is the
    first row of cell c after the current lower time limit; it only moves
    forward, so calls must cover increasing ``start`` values with the same
    cursor array. Same-shot pairs add to ``same[label]``; a mixed pair adds to
    both shots' rows of ``cross``, so the mixed total is ``cross.sum(0) // 2``.
    """
    cdef:
        Py_ssize_t n, position, end, n_cells = cell_starts.shape[0] - 1
        int du, dv, index
        cnp.int64_t cell, cu, cv, n_cells_u, label_n, label_i
        double t_n, u_n, v_n, spatial_n, cut_off_plus, delta_t_plus, bin_width_inv
    if bins <= 0:
        raise ValueError("bins must be a positive integer")
    if dim < 0 or dim > 2:
        raise ValueError("dim must be 0 (t), 1 (u), or 2 (v)")
    if (txy.shape[1] != 3 or cell_txy.shape[1] != 3 or labels.shape[0] != txy.shape[0]
            or event_cell.shape[0] != txy.shape[0] or cell_txy.shape[0] != txy.shape[0]
            or cell_labels.shape[0] != txy.shape[0]):
        raise ValueError("pooled events, labels and cells must have matching lengths")
    if n_cells_v <= 0 or n_cells % n_cells_v != 0 or cell_cursor.shape[0] != n_cells:
        raise ValueError("cell arrays do not describe a dense u-v grid")
    if same.shape[1] != bins or cross.shape[1] != bins or same.shape[0] != cross.shape[0]:
        raise ValueError("histogram arrays must have shape (shots, bins)")
    n_cells_u = n_cells // n_cells_v
    bin_width_inv = bins / (delta_t, delta_u, delta_v)[dim]
    with nogil:
        for n in range(start, stop):
            t_n = txy[n, 0]
            u_n = txy[n, 1]
            v_n = txy[n, 2]
            spatial_n = txy[n, dim]
            label_n = labels[n]
            cut_off_plus = t_n + cut_off
            delta_t_plus = t_n + delta_t
            cu = event_cell[n] // n_cells_v
            cv = event_cell[n] - cu * n_cells_v
            for du in range(-1, 2):
                if cu + du < 0 or cu + du >= n_cells_u:
                    continue
                for dv in range(-1, 2):
                    if cv + dv < 0 or cv + dv >= n_cells_v:
                        continue
                    cell = (cu + du) * n_cells_v + cv + dv
                    end = cell_starts[cell + 1]
                    position = cell_cursor[cell]
                    while position < end and not cell_txy[position, 0] > cut_off_plus:
                        position += 1
                    cell_cursor[cell] = position
                    while position < end and cell_txy[position, 0] < delta_t_plus:
                        if (abs(cell_txy[position, 1] - u_n) <= delta_u
                                and abs(cell_txy[position, 2] - v_n) <= delta_v):
                            index = <int>(abs(cell_txy[position, dim] - spatial_n) * bin_width_inv)
                            if 0 <= index < bins:
                                label_i = cell_labels[position]
                                if label_i == label_n:
                                    same[label_n, index] += 1
                                else:
                                    cross[label_n, index] += 1
                                    cross[label_i, index] += 1
                        position += 1
