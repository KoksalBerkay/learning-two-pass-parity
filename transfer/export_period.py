"""Export exact winners of certified general-L period records to a Lean finite certificate."""
from fractions import Fraction
from math import gcd
from pathlib import Path
import json
import sys
from certify_period import layers, network, box_L, audit_L

root = Path(__file__).resolve().parent


def winner(row):
    values = list(map(Fraction, row))
    assert values.count(max(values)) == 1
    return values.index(max(values))


def generate():
    folders = ("L3", "L5", "shared", "parallel")
    paths = []
    for sub in folders:
        for p in sorted((root / "period" / sub).glob("*.json")):
            d = json.loads(p.read_text())
            status, _ = audit_L(d, "0.02")
            if status == "PASS":
                paths.append(p)
    assert len(paths) == 109, len(paths)
    lines = ["import Phase", "open Phase", "namespace PeriodFitted", "def data : List RecordP := ["]
    for path in paths:
        d = json.loads(path.read_text())
        L = d["L"]
        P = 4 * L
        k = d["k"]
        target = list(range(k))
        letters = list(zip([1 + winner(row) for row in d["lexical"]], d["roles"], strict=True))
        params = layers(d)
        g = gcd(P, *(m for m, r in letters))
        letters = [(m // g, r) for m, r in letters]
        pred = []
        for i in range(P):
            scores = network(params, box_L(L, (g * i) % P, "0.02"))
            winners = [a for a, v in enumerate(scores)
                       if all((v - u).l > 0 for b, u in enumerate(scores) if a != b)]
            assert len(winners) == 1
            pred.append(winners[0])
        c = next(s for s in range(k) if all((m * s) % k == r % k for m, r in letters)
                 and all(target[(i * s) % k] == y for i, y in enumerate(pred)))
        lines.append(f"  ⟨{P}, {k}, {c}, {letters}, {target}, {pred}⟩, -- {path.parent.name}/{d['seed']}")
    lines[-1] = lines[-1].replace("⟩,", "⟩")
    lines.extend([
        "]",
        "",
        "set_option maxHeartbeats 12000000 in",
        "theorem allCorrect : ∀ d ∈ data, CorrectP d := by",
        "  apply collectionPSound",
        "  decide +kernel",
        "end PeriodFitted",
        "",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    path = root.parent / "lean" / "PeriodFitted.lean"
    text = generate()
    if "--write" in sys.argv:
        path.write_text(text)
    elif path.read_text() != text:
        raise SystemExit("Stored Lean period records differ from exact winners")
    print("109 general-L phase decisions and mass tables matched")
