"""Bounded candidate list and minimax selection, independent of GPU imports."""
import math


def candidates():
    result = [{"id": "dense_native", "family": "dense"},
              {"id": "dense_fused", "family": "dense"},
              {"id": "dense_dot", "family": "dense", "bm": 32, "bk": 32}]
    # Historical union consumer is an explicit component reference at both sizes.
    for gm in (4, 8, 16):
        result.append({"id": f"union_m{gm}", "family": "c", "gm": gm, "bk": 32, "bn": 128})
    for family in ("packed", "blocks"):
        for gm in (4, 8, 16):
            for bn in (64, 128):
                result.append({"id": f"{family}_m{gm}_n{bn}", "family": family,
                               "gm": gm, "bk": 32, "bn": bn})
    return result


def choose(cells, specs, promotion_ratio=0.95):
    """Each cell is one threshold/split; require qualification in EVERY cell.

    A fixed candidate must beat its fixed matched dense choice in every cell.
    Confirmation data veto a development choice; it cannot choose a replacement.
    """
    development = [c for c in cells if c["split"] == "development"]
    confirmation = [c for c in cells if c["split"] == "confirmation"]
    if not development or not confirmation:
        raise ValueError("Both training splits required")
    names = {s["id"]: s for s in specs}

    def valid(name, rows):
        return all(name in c["metrics"] and c["metrics"][name]["qualified"]
                   and math.isfinite(c["metrics"][name]["host_ms"])
                   and c["metrics"][name]["host_ms"] > 0 for c in rows)

    dense = [n for n, s in names.items() if s["family"] == "dense" and valid(n, cells)]
    if not dense:
        raise ValueError("No qualified dense control")
    dense_choice = min(dense, key=lambda n: max(
        c["metrics"][n]["host_ms"] / min(c["metrics"][d]["host_ms"] for d in dense)
        for c in development))

    def ratio(n, rows):
        return max(c["metrics"][n]["host_ms"] / c["metrics"][dense_choice]["host_ms"] for c in rows)

    sparse = [n for n, s in names.items() if s["family"] != "dense" and valid(n, development)]
    winner = min(sparse, key=lambda n: ratio(n, development)) if sparse else dense_choice
    promoted = (winner != dense_choice and ratio(winner, development) <= promotion_ratio
                and valid(winner, confirmation) and ratio(winner, confirmation) <= promotion_ratio)
    return {"dense": dense_choice, "selected": winner if promoted else dense_choice,
            "development_winner": winner, "promoted": promoted,
            "development_ratio": ratio(winner, development),
            "confirmation_ratio": ratio(winner, confirmation) if valid(winner, confirmation) else None}
