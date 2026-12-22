"""Budget rules for D2 (agreed 22 Dec 2026). Every rule here has a unit test.

1. Same rows as G, F and old D: read from sft/rows/<env>.json, which
   scripts/export_train_rows.py copied out of old D's checkpoints ("train_rows").
2. A model trained at budget n only ever touches those n rows (BudgetView raises otherwise).
3. Every batch has exactly min(n, batch_size) transitions, so the collapse guards always get
   enough rows (no tiny last batch).
4. Steps per budget = max(min_steps, epochs * ceil(n / batch)); the two numbers come from a
   pilot on tuning rows, never on test rows.
5. Tuning rows (for the pilot and the decoder's noise level) are training-pool rows that no
   budget uses and that are not held-out evaluation rows. They are the same for every seed.
6. Seeds change the starting weights, batch order and reshuffled views, never the rows.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Iterator


def load_buffer(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_rows(path: str, n_items: int) -> dict:
    """Load sft/rows/<env>.json and check it: sizes, inside the buffer, nested budgets."""
    info = json.loads(Path(path).read_text())
    budgets = {int(b): [int(i) for i in rows] for b, rows in info["budgets"].items()}
    if info.get("n_buffer_rows") not in (None, n_items):
        raise ValueError(f"rows file was made for a buffer of {info['n_buffer_rows']} rows, "
                         f"this buffer has {n_items}")
    order = sorted(budgets)
    for b in order:
        rows = budgets[b]
        if len(rows) != b or len(set(rows)) != b:
            raise ValueError(f"budget {b}: expected {b} distinct rows, got {len(set(rows))}")
        if min(rows) < 0 or max(rows) >= n_items:
            raise ValueError(f"budget {b}: row outside the buffer")
    for a, b in zip(order, order[1:]):
        if budgets[b][:a] != budgets[a]:
            raise ValueError(f"budgets {a} and {b} are not nested")
    val = info.get("val_rows") or []
    if set(val) & set(budgets[order[-1]]):
        raise ValueError("held-out evaluation rows overlap the training rows")
    return {"budgets": budgets, "val_rows": [int(i) for i in val]}


def tuning_rows(rows_info: dict, n_items: int, limit: int = 200, seed: int = 12345) -> list[int]:
    """Rows used by no budget and not held out for evaluation; fixed for every training seed."""
    used = set(rows_info["val_rows"])
    for rows in rows_info["budgets"].values():
        used |= set(rows)
    spare = [i for i in range(n_items) if i not in used]
    random.Random(seed).shuffle(spare)
    return sorted(spare[:limit])


class BudgetView:
    """The only door to the training data at one budget."""

    def __init__(self, items: list[dict], rows: list[int], budget: int):
        if len(rows) != budget:
            raise ValueError(f"budget {budget} needs {budget} rows, got {len(rows)}")
        self._items = items
        self.rows = list(rows)
        self.budget = budget
        self._allowed = set(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def get(self, row: int) -> dict:
        if row not in self._allowed:
            raise PermissionError(f"row {row} is outside budget n={self.budget}")
        return self._items[row]


def batch_size_for(budget: int, batch_size: int) -> int:
    return min(budget, batch_size)


def steps_for(budget: int, batch_size: int, epochs: float, min_steps: int) -> int:
    return max(int(min_steps), int(math.ceil(epochs * math.ceil(budget / batch_size_for(budget, batch_size)))))


def batches(view: BudgetView, batch_size: int, seed: int) -> Iterator[list[int]]:
    """Endless stream of batches, each exactly min(n, batch_size) distinct rows of the budget.

    Each pass is a fresh shuffle; a batch that would run past the end of a pass is filled
    from the next pass (skipping rows already in the batch), so no batch is ever short.
    """
    size = batch_size_for(len(view), batch_size)
    rng = random.Random(seed)
    order: list[int] = []
    while True:
        batch: list[int] = []
        skipped: list[int] = []
        while len(batch) < size:
            if not order:
                order = view.rows[:]
                rng.shuffle(order)
            row = order.pop()
            if row in batch:
                skipped.append(row)      # already in this batch: keep it for the next one
            else:
                batch.append(row)
        order.extend(skipped)            # pop() takes from the end, so these come next
        yield batch
