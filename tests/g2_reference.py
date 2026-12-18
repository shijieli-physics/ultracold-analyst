"""Pairwise G2 reference used as an exact oracle for the pooled production kernels.

This is the pre-1.7 per-shot implementation: ``G2Calculator.task`` for the
same-shot counts and ``task_2`` for every requested ordered shot pair.
"""

import numpy as np

from ultracold_analyst.g2core1 import G2Calculator


def same_shot(processor, file, calculator):
    """Selected events of one file and their same-shot pair histogram."""

    txy = processor._selected_events(file)
    return [txy, np.asarray(calculator.task(txy), dtype=np.int64)]


def task_general(processor, files, indexs):
    """Same-shot and pairwise mixed-shot counts, as ``task_batch`` returns them."""

    indexs = np.asarray(indexs, dtype=np.int64)
    pairs = np.zeros(processor.bins, dtype=np.int64)
    pairs_g = np.zeros(processor.bins, dtype=np.int64)
    txy_pool = []
    file_length = []
    pair_div = []
    g2_fun = G2Calculator(processor.delta, processor.bins, processor.cutoff, processor.dim, pairs_g)
    for file in files:
        txy, file_pairs = same_shot(processor, file, g2_fun)
        txy_pool.append(txy)
        pairs += file_pairs
        file_length.append(txy.shape[0])
        pair_div.append(file_pairs)
    for pair_index in indexs:
        g2_fun.task_2(txy_pool[pair_index[0]], txy_pool[pair_index[1]])

    file_length_np = np.asarray(file_length, dtype=np.float64)
    if indexs.shape[0]:
        mixed_weights = (file_length_np[indexs[:, 0]] * file_length_np[indexs[:, 1]])
        pairs_length = float(np.sum(np.power(mixed_weights, processor.k / 2)))
    else:
        pairs_length = 0.0
    return pairs, pairs_g, file_length, pairs_length, pair_div
