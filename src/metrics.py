"""Evaluation metrics for the network estimation experiment."""

from __future__ import annotations

from collections import deque
from typing import Dict, FrozenSet, Set, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Power and size
# ---------------------------------------------------------------------------

def compute_power(
    detected_edges: Set[Tuple[int, int]],
    true_edges: Set[Tuple[int, int]],
) -> float:
    """Power = TP / (TP + FN) = fraction of true edges that are detected.

    Returns 1.0 when true_edges is empty (vacuously perfect).
    """
    if not true_edges:
        return 1.0
    tp = len(detected_edges & true_edges)
    return tp / len(true_edges)


def compute_size(
    detected_edges: Set[Tuple[int, int]],
    true_edges: Set[Tuple[int, int]],
    n: int,
) -> float:
    """Size = FP / (FP + TN) = false-positive rate over null edges.

    All ordered (i, j) pairs with i ≠ j and (i, j) ∉ true_edges are 'nulls'.
    Returns 0.0 when there are no null edges.
    """
    all_edges: Set[Tuple[int, int]] = {
        (i, j) for i in range(n) for j in range(n) if i != j
    }
    null_edges = all_edges - true_edges
    if not null_edges:
        return 0.0
    fp = len(detected_edges - true_edges)
    return fp / len(null_edges)


# ---------------------------------------------------------------------------
# RMSE
# ---------------------------------------------------------------------------

def rmse(phi_hat: np.ndarray, Phi_true: np.ndarray) -> float:
    """Root-mean-squared error over all matrix entries."""
    diff = phi_hat - Phi_true
    return float(np.sqrt(np.mean(diff ** 2)))


# ---------------------------------------------------------------------------
# Graph reachability classification
# ---------------------------------------------------------------------------

def _has_path(Phi: np.ndarray, src: int, dst: int) -> bool:
    """BFS check: is dst reachable from src following nonzero edges of Phi?"""
    n = Phi.shape[0]
    visited = {src}
    queue = deque([src])
    while queue:
        node = queue.popleft()
        if node == dst:
            return True
        for nb in range(n):
            if nb not in visited and abs(Phi[node, nb]) > 1e-12:
                visited.add(nb)
                queue.append(nb)
    return False


def classify_zero_edges(Phi: np.ndarray) -> Dict[str, Set[Tuple[int, int]]]:
    """Classify off-diagonal zero entries of Phi into reachable and unreachable.

    An entry Phi[i, j] == 0 is 'reachable' when there exists a directed path
    from j to i through nonzero entries of Phi, and 'unreachable' otherwise.

    Returns
    -------
    dict with keys ``'reachable'`` and ``'unreachable'``, each a set of (i,j).
    """
    n = Phi.shape[0]
    reachable: Set[Tuple[int, int]] = set()
    unreachable: Set[Tuple[int, int]] = set()
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if abs(Phi[i, j]) > 1e-12:
                continue  # nonzero entry — skip
            if _has_path(Phi, j, i):
                reachable.add((i, j))
            else:
                unreachable.add((i, j))
    return {"reachable": reachable, "unreachable": unreachable}


# ---------------------------------------------------------------------------
# Reachability-based false-positive rate
# ---------------------------------------------------------------------------

def reachability_unreachable_rate(
    phi_hat: np.ndarray,
    Phi_true: np.ndarray,
    threshold: float = 1e-6,
) -> float:
    """False-positive rate among unreachable zero edges.

    For each edge (i, j) that is zero AND unreachable in Phi_true, counts it
    as a false positive if |phi_hat[i, j]| > threshold.

    Returns 0.0 when there are no unreachable zero edges.
    """
    classified = classify_zero_edges(Phi_true)
    unreachable = classified["unreachable"]
    if not unreachable:
        return 0.0
    fp = sum(1 for (i, j) in unreachable if abs(phi_hat[i, j]) > threshold)
    return fp / len(unreachable)


# ---------------------------------------------------------------------------
# RMSE-rate shrink factors
# ---------------------------------------------------------------------------

def rmse_rate_shrink_factors(
    rmse_sequence: list[float],
    T_sequence: list[int] | None = None,
) -> np.ndarray:
    """Compute consecutive shrink factors of an RMSE sequence.

    shrink_factors[k] = rmse_sequence[k] / rmse_sequence[k+1]

    A factor of 2.0 indicates RMSE halved from one step to the next, consistent
    with a 1/√T convergence rate when T doubles each step.

    Parameters
    ----------
    rmse_sequence : ordered list of RMSE values (largest T first or last is fine;
                    direction is preserved).
    T_sequence    : ignored; retained for API compatibility.

    Returns
    -------
    np.ndarray of length len(rmse_sequence) - 1.
    """
    r = np.asarray(rmse_sequence, dtype=float)
    return r[:-1] / r[1:]
