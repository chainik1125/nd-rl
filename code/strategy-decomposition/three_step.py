"""Identify connected forward applications feeding the left conjunct in ND certificates."""

from proof_methods import decompose


def evidence(lines):
    live = decompose(lines).live
    origins, rules, forward = {}, {}, set()
    result = {label: [] for label in ("forward", "left", "triple")}
    for line in lines:
        idx = line.idx
        refs = [origins[r] for r in line.refs]
        origins[idx] = refs[0] if line.rule == "R" else idx
        rules[idx] = line.rule
        if line.rule == "IMPE" and rules[refs[1]] == "IMPE":
            forward.add(idx)
            result["forward"].append((idx, idx in live))
        if line.rule == "ANDI" and rules[refs[0]] == "IMPE":
            result["left"].append((idx, idx in live))
            if refs[0] in forward:
                result["triple"].append((idx, idx in live))
    return result
