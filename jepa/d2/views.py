"""Reshuffled "views" of an observation: same meaning, different text.

Used in two ways (D2 design, step 3, point 5):
  * the collapse guards get more rows at small budgets (n = 32 has only 32 transitions);
  * the predictor learns that a reshuffled observation leads to the same next state
    (the "good views" idea from Balestriero and LeCun).

What changes (never the facts):
  * the order of the [SECTION] blocks;
  * the order of items in the [ADMISSIBLE] list ("a | b | c");
  * the order of tab-indented item lines inside a section (ByteSized32 rooms/inventory).
"""

from __future__ import annotations

import random
import re

_SECTION = re.compile(r"(?m)^\[([A-Z_]+)\]")


def split_sections(obs: str) -> tuple[str, list[str]]:
    """Return (text before the first section, list of section blocks incl. their header)."""
    starts = [m.start() for m in _SECTION.finditer(obs)]
    if not starts:
        return obs, []
    head = obs[:starts[0]]
    blocks = [obs[a:b].rstrip("\n") for a, b in zip(starts, starts[1:] + [len(obs)])]
    return head, blocks


def _shuffle_block(block: str, rng: random.Random) -> str:
    if block.startswith("[ADMISSIBLE]"):
        items = [a.strip() for a in block[len("[ADMISSIBLE]"):].split("|") if a.strip()]
        rng.shuffle(items)
        return "[ADMISSIBLE] " + " | ".join(items)
    lines = block.split("\n")
    first, rest = lines[0], lines[1:]
    tabbed = [i for i, line in enumerate(rest) if line.startswith("\t")]
    if len(tabbed) > 1:
        picked = [rest[i] for i in tabbed]
        rng.shuffle(picked)
        for i, line in zip(tabbed, picked):
            rest[i] = line
    return "\n".join([first] + rest)


def reshuffled_view(obs: str, rng: random.Random) -> str:
    """A reshuffled copy of `obs`. Text without sections is returned unchanged."""
    head, blocks = split_sections(obs)
    if not blocks:
        return obs
    blocks = [_shuffle_block(b, rng) for b in blocks]
    rng.shuffle(blocks)
    return head + "\n".join(blocks)


def same_facts(a: str, b: str) -> bool:
    """True if two observations contain the same sections with the same items (order ignored)."""
    def canon(obs):
        head, blocks = split_sections(obs)
        out = []
        for blk in blocks:
            if blk.startswith("[ADMISSIBLE]"):
                out.append(("[ADMISSIBLE]", tuple(sorted(
                    x.strip() for x in blk[len("[ADMISSIBLE]"):].split("|") if x.strip()))))
            else:
                out.append(tuple(sorted(blk.split("\n"))))
        return head, tuple(sorted(out, key=repr))
    return canon(a) == canon(b)
