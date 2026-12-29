"""Three ways to turn the evidence into an order: copies, very wide, step by step.

Each returns the chosen columns, best first, the score of every column, and one
record per chosen column.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from panelary.pyra._select._evidence import Evidence

Choice = tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]


def by_copies(
    e: Evidence, z: np.ndarray, k: int, take: np.ndarray | None
) -> Choice | None:
    """Rank near-copies of a numeric target by their worst quarter of the rows.

    After one near-copy only noise is left, and going step by step would rank the
    other columns on that noise. ``None`` when no column holds up as a copy.
    """
    signed = e.a * np.sign(e.linear)
    loss = (signed - z[:, 0]) ** 2
    if take is not None:
        loss = loss[:, np.argsort(take)]
    worst = np.maximum.reduce(
        [part.mean(1) for part in np.array_split(loss, 4, axis=1)]
    )
    if worst.min() >= 0.02:
        return None
    score = np.where(e.varies, -worst, -np.inf)
    order = np.argsort(-score, kind="stable")
    # Exact copies of a column go to the back of the queue.
    first: dict[bytes, int] = {}
    for j in order:
        first.setdefault(signed[j].tobytes(), j)
    unique = np.array(list(first.values()))
    order = np.r_[unique, order[~np.isin(order, unique)]]
    chosen = order[e.varies[order]][:k]
    records = [
        {
            "column": int(j),
            "linear": float(e.line[j]),
            "worst_quarter_loss": float(worst[j]),
        }
        for j in chosen
    ]
    return chosen, score, records


def _deletion_cost(a: np.ndarray, z: np.ndarray, ridge: float) -> np.ndarray:
    """How much worse one ridge fit on all columns gets without each of them.

    Exact, from a single solve in the number of rows.
    """
    d, n = a.shape
    gram = a.T @ a
    gram.flat[:: n + 1] += ridge
    inv = np.linalg.solve(gram, np.eye(n))
    beta = a @ (inv @ z)
    leverage = np.empty(d)
    step = max(1, 262144 // n)
    for start in range(0, d, step):
        part = slice(start, start + step)
        b = a[part]
        leverage[part] = np.einsum("ij,ij->i", b @ inv, b)
    cost = ridge * np.einsum("ij,ij->i", beta, beta)
    return np.asarray(cost / np.maximum(1 - leverage, 1.0e-12))


def by_ridge(e: Evidence, z: np.ndarray, k: int) -> Choice:
    """Rank thousands of columns at once, with one ridge fit on up to 512 rows."""
    d, n = e.a.shape
    design = e.a
    if n > 512:
        sample = np.random.default_rng(27).choice(n, 512, replace=False)
        design = np.ascontiguousarray(e.a[:, sample])
        design -= design.mean(axis=1, keepdims=True)
        z = z[sample]
    size = len(z)
    design = design / np.maximum(np.linalg.norm(design, axis=1, keepdims=True), 1e-12)
    drop = _deletion_cost(design, (z - z.mean(0)) / np.sqrt(size), 0.1 * d / size)
    # Both kinds of evidence count the same: each sums to one.
    alone = e.alone
    score = alone / max(alone.sum(), 1e-12) + drop / max(drop.sum(), 1e-12)
    score[~e.varies] = -1
    order = np.argsort(-score, kind="stable")
    if e.group and e.gain * len(e.group) > alone.max():
        order = np.r_[e.group, order[~np.isin(order, e.group)]]
    chosen = order[e.varies[order]][:k]
    records = [
        {
            "column": int(j),
            **e.row(j),
            "deletion": float(drop[j]),
            "merit": float(score[j]),
        }
        for j in chosen
    ]
    return chosen, score, records


def by_steps(e: Evidence, k: int, classes: bool) -> Choice:
    """Pick columns one by one, each for what it adds to those already in."""
    a = e.a
    d, n = a.shape
    alone = e.alone
    if classes:
        # Whole numbers, whose products are exact on every machine.
        scale = 127 / np.maximum(np.max(abs(a), axis=1, keepdims=True), 1e-12)
        a = np.copysign(np.floor(abs(a) * scale + (0.5 + 1e-12)), a)
        total = a.sum(1)
        norm = n * np.einsum("ij,ij->i", a, a) - total * total
        inverse = 1 / np.sqrt(np.maximum(norm, 1))
    else:
        a = np.ascontiguousarray(a[:, :: max(1, n // 1024)], dtype=np.float32)
        a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1.0e-12)
    residual = e.linear.copy()
    left = np.ones(d)  # the share of each column that the picks leave unexplained
    chol = np.zeros((k, d), float if classes else np.float32)
    chosen: list[int] = []
    pending: list[int] = []
    records = []
    for i in range(k):
        conditional = np.sum(residual**2, axis=1) / left
        merit = 0.27 * alone * np.sqrt(left) + 0.73 * (
            conditional + np.maximum(e.bins - e.line, 0) * left
        )
        merit[~e.varies] = -np.inf
        merit[chosen] = -np.inf
        top = merit.max()
        if top == -np.inf:
            break
        # Rounding can turn near ties around. For classes, the first one wins.
        j = int(np.argmax(merit >= top - 1.0e-12) if classes else merit.argmax())
        if e.group and not pending and e.gain * (1 if i else len(e.group)) > merit[j]:
            rest = [g for g in e.group if g not in chosen]
            if len(rest) <= k - i:
                pending = rest
        if pending:
            j = pending.pop(0)
        chosen.append(j)
        records.append(
            {
                "column": j,
                **e.row(j),
                "conditional": float(conditional[j]),
                "redundancy": float(1 - left[j]),
                "merit": float(merit[j]),
            }
        )
        if i + 1 == k:
            break
        corr = a @ a[j]
        if classes:
            corr = (n * corr - total * total[j]) * inverse * inverse[j]
        u = (corr - chol[:i, j] @ chol[:i]) / np.sqrt(left[j] + 0.08)
        chol[i] = u
        residual -= u[:, None] * residual[j] / np.sqrt(left[j] + 0.08)
        left = np.maximum(left - u * u, 0.01)
    return np.asarray(chosen, dtype=int), alone, records
