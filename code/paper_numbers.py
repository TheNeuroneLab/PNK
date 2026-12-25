"""Writes results/paper_numbers.json: every value that the paper takes from results/, grouped by table, figure and running text.
Table bodies are LaTeX rows; figure entries are plotted coordinates. Needs the rtx_*.pkl files, see the README."""
import json, os
from gen import G
K = json.load(open("paper_keys.json"))
out = {place: {k: G[k] for k in keys} for place, keys in K.items()}
f = "../results/paper_numbers.json"
old = json.load(open(f)) if os.path.exists(f) else None
json.dump(out, open(f, "w"), indent=1, ensure_ascii=False)
print("values written:", sum(map(len, out.values())))
if old is not None:
    d = [(p, k) for p in out for k in out[p] if old.get(p, {}).get(k) != out[p][k]]
    print("identical to the stored file" if not d else f"changed: {d}")
