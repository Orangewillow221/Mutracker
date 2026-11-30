"""Spatial smoothing with explicit point connectivity and optional weights."""
from __future__ import annotations

import numpy as np


def smooth_pose_graph(
    points: np.ndarray,
    edges: list[tuple[int, int]],
    weights: dict[int, float] | None = None,
    *,
    strength: float = 0.3,
    passes: int = 2,
) -> np.ndarray:
    """Smooth degree-two nodes along a graph in the supplied point order.

    Degree-one nodes and junctions stay fixed. Per-node weights override
    the default weight of 1 for degree-two nodes. Missing coordinates stay
    missing. No connectivity is inferred from the order of user clicks.
    """
    result = np.array(points, dtype=float, copy=True)
    neighbors = [set() for _ in range(result.shape[1])]
    for a, b in edges:
        if a == b or not (0 <= a < len(neighbors) and 0 <= b < len(neighbors)):
            raise ValueError(f"Invalid edge {(a, b)}")
        neighbors[a].add(b)
        neighbors[b].add(a)
    for _ in range(passes):
        for i, adjacent in enumerate(neighbors):
            if len(adjacent) != 2:
                continue
            a, b = sorted(adjacent)
            weight = (weights or {}).get(i, 1.0)
            if weight == 0:
                continue
            valid = np.isfinite(result[:, [a, i, b]]).all(axis=(1, 2))
            result[valid, i] += strength * weight * (
                (result[valid, a] + result[valid, b]) * 0.5 - result[valid, i]
            )
    return result
