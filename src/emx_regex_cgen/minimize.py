"""DFA post-processing: an explicit dead state, Hopcroft's minimisation and
renumbering (dead state 0, initial state 1, accepting states last)."""

from __future__ import annotations


def _add_dead_state(dfa: dict) -> dict:
    """Ensure every (state, byte) pair has a transition.

    Missing transitions are redirected to an explicit *dead state* that
    loops to itself on every byte.
    """
    n = dfa["num_states"]
    trans = dict(dfa["transitions"])
    dead = n
    needs_dead = False

    for s in range(n):
        for b in range(256):
            if (s, b) not in trans:
                trans[(s, b)] = dead
                needs_dead = True

    if not needs_dead:
        return dfa

    for b in range(256):
        trans[(dead, b)] = dead

    return {
        "num_states": dead + 1,
        "initial": dfa["initial"],
        "accept": dfa["accept"],
        "transitions": trans,
    }


def _minimize_dfa(dfa: dict) -> dict:
    """Hopcroft's DFA minimisation."""
    n = dfa["num_states"]
    accept = dfa["accept"]
    trans = dfa["transitions"]
    initial = dfa["initial"]

    if n <= 1:
        return dfa

    accept_s = set(accept)
    non_accept_s = set(range(n)) - accept_s
    state_map, num_blocks = _refine_partition(n, trans, [accept_s, non_accept_s])

    new_trans: dict[tuple[int, int], int] = {}
    new_accept: set[int] = set()
    for (s, b), t in trans.items():
        new_trans[(state_map[s], b)] = state_map[t]
    for s in accept:
        new_accept.add(state_map[s])

    return {
        "num_states": num_blocks,
        "initial": state_map[initial],
        "accept": new_accept,
        "transitions": new_trans,
    }


def _refine_partition(
    n: int, trans: dict[tuple[int, int], int], partition: list[set[int]]
) -> tuple[list[int], int]:
    """Hopcroft's partition refinement of a complete DFA.

    Splits the blocks of *partition* until states in one block agree on
    the block of every successor.  Returns the block of each state, blocks
    numbered by their smallest state, and the number of blocks.
    """
    # Symbols with the same column (the same successor in every state)
    # split alike: refine on one representative each.  The coarsest
    # partition is unique, so this changes nothing but the run time.
    columns: dict[int, list[int | None]] = {}
    for (s, b), t in trans.items():
        col = columns.get(b)
        if col is None:
            col = columns[b] = [None] * n
        col[s] = t
    reps: dict[tuple, int] = {}
    for b, col in columns.items():
        reps.setdefault(tuple(col), b)

    # Reverse transitions: target -> [(symbol, source), ...]
    reverse: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for b in reps.values():
        for s, t in enumerate(columns[b]):
            if t is not None:
                reverse[t].append((b, s))

    # Blocks are addressed by id; a split keeps the id for one half and
    # appends the other, so the worklist can hold ids (O(1) membership).
    blocks: list[set[int]] = [set(b) for b in partition if b]
    block_of = [0] * n
    for i, block in enumerate(blocks):
        for st in block:
            block_of[st] = i
    work = list(range(len(blocks)))
    in_work = [True] * len(blocks)

    while work:
        a_id = work.pop()
        in_work[a_id] = False
        # X[c] = states that move into the splitter on byte c.
        X: dict[int, set[int]] = {}
        for a in blocks[a_id]:
            for c, src in reverse[a]:
                X.setdefault(c, set()).add(src)
        for c in sorted(X):
            touched: dict[int, set[int]] = {}
            for st in X[c]:
                touched.setdefault(block_of[st], set()).add(st)
            for y_id, inter in touched.items():
                y = blocks[y_id]
                if len(inter) == len(y):
                    continue
                y -= inter
                new_id = len(blocks)
                blocks.append(inter)
                for st in inter:
                    block_of[st] = new_id
                if in_work[y_id]:
                    work.append(new_id)
                    in_work.append(True)
                else:
                    small = new_id if len(inter) <= len(y) else y_id
                    work.append(small)
                    in_work.append(small == new_id)
                    in_work[y_id] = in_work[y_id] or small == y_id

    # Number the blocks by their smallest state (stable output).
    P = sorted(blocks, key=min)

    state_map = [0] * n
    for i, part in enumerate(P):
        for s in part:
            state_map[s] = i
    return state_map, len(P)


def _renumber(dfa: dict) -> dict:
    """Renumber states so that dead-state = 0, initial-state = 1, and all
    accepting states are grouped at the end (indices >= *first_accept*).

    This ordering allows the generated C matcher to use the efficient test
    ``return state >= first_accept;`` instead of a boolean lookup table.
    """
    n = dfa["num_states"]
    trans = dfa["transitions"]
    accept = dfa["accept"]
    initial = dfa["initial"]

    # Find dead state: non-accepting, all self-loops
    dead = None
    for s in range(n):
        if s in accept:
            continue
        if all(trans.get((s, b), s) == s for b in range(256)):
            dead = s
            break

    mapping: dict[int, int] = {}
    nxt = 0
    # 1. dead state → 0
    if dead is not None:
        mapping[dead] = 0
        nxt = 1
    # 2. initial state (if non-accepting) → next slot
    if initial not in mapping and initial not in accept:
        mapping[initial] = nxt
        nxt += 1
    # 3. remaining non-accepting states
    for s in range(n):
        if s not in mapping and s not in accept:
            mapping[s] = nxt
            nxt += 1
    # All states with index < first_accept are non-accepting.
    first_accept = nxt
    # 4. initial state (if accepting) → first accepting slot
    if initial not in mapping:
        mapping[initial] = nxt
        nxt += 1
    # 5. remaining accepting states
    for s in range(n):
        if s not in mapping:
            mapping[s] = nxt
            nxt += 1

    new_trans: dict[tuple[int, int], int] = {}
    new_accept: set[int] = set()
    for (s, b), t in trans.items():
        new_trans[(mapping[s], b)] = mapping[t]
    for s in accept:
        new_accept.add(mapping[s])

    return {
        "num_states": n,
        "initial": mapping[initial],
        "accept": new_accept,
        "first_accept": first_accept,
        "transitions": new_trans,
    }
