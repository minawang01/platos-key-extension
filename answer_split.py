# Run from transfer.ipynb, after the SAE cell, with:  %run -i answer_split.py
"""When the mapped donor state gives the same answer as the recipient's own state, did the same features fire?

For each held-out subject, patch a prompt about a different subject (same relation) three ways: not at all, with the
recipient's own state, and with the donor's mapped state. Then split the subjects by whether the last two agree.
"""
import re

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

N_SUBJECTS = 600      # held-out subjects to test (the test split has more than Step 3 keeps)
ANSWER_TOKENS = 12
SPECIFIC = 0.10       # a feature is "specific" if it fires on fewer than 10% of the training facts


def encode(Z):
    with torch.no_grad():
        return torch.cat([sae.encode(z.float().to(device)).cpu() for z in Z.split(128)])


def answer(text):
    """The first phrase of a completion, normalized: ' Paris, which is...' -> 'paris'."""
    first = re.split(r"[.,;:\n(]", text.strip(), maxsplit=1)[0].lower()
    return re.sub(r"^(the|a|an) ", "", re.sub(r"[^\w\s]", "", first).strip())


# 1. Held-out subjects, each paired with a context prompt that has the same relation and a different answer.
rng = random.Random(SEED)
seen = {entity_key(facts[r].subject) for r in train_both}
pool = list((fact_splits(FACTS_PATH) or make_splits(facts))["test"])
rng.shuffle(pool)
targets, contexts = [], []
for r in pool:
    t = facts[r]
    if entity_key(t.subject) in seen:
        continue
    options = [facts[c] for c in pool if facts[c].relation == t.relation
               and entity_key(facts[c].subject) != entity_key(t.subject) and not answers_overlap(facts[c], t)]
    if options:
        seen.add(entity_key(t.subject))
        targets.append(t)
        contexts.append(rng.choice(options))
    if len(targets) == N_SUBJECTS:
        break

# 2. States from both models. The donor was freed earlier, so load it again for a moment.
Z_own, _, _ = extract_states(recipient, tok_b, targets, lb, batch_size, 1, device)
_donor, _tok = load_model(donor_spec, device=device, dtype=dtype_name)
Z_map = pk.transform(extract_states(_donor, _tok, targets, la, batch_size, 1, device)[0])
del _donor, _tok
free_memory()
Z_own, Z_map = Z_own.float().cpu(), Z_map.float().cpu()

# 3. The swaps.
out = {name: generate_with_swap(recipient, tok_b, contexts, lb, Z, batch_size, ANSWER_TOKENS, device)
       for name, Z in [("none", None), ("own", Z_own), ("mapped", Z_map)]}

# 4. How similar are the features?
F_own, F_map = encode(Z_own), encode(Z_map)
rarity = (encode(Z_b_all) > 0).float().mean(0)
specific = rarity < SPECIFIC
kept = torch.minimum(F_own, F_map)
split = pd.DataFrame({
    "subject": [t.subject for t in targets], "relation": [t.relation for t in targets],
    "context": [c.subject for c in contexts],
    "no swap": out["none"], "own state": out["own"], "mapped state": out["mapped"],
    "same answer": [answer(a) == answer(b) for a, b in zip(out["own"], out["mapped"])],
    "own correct": [grade(a, t).correct for a, t in zip(out["own"], targets)],
    "own swap worked": [answer(a) != answer(b) for a, b in zip(out["own"], out["none"])],
    "shared features": ((F_own > 0) & (F_map > 0)).sum(1).tolist(),
    "shared specific features": ((F_own > 0) & (F_map > 0))[:, specific].sum(1).tolist(),
    "activation kept": (kept.sum(1) / F_own.sum(1)).tolist(),
    "specific activation kept": (kept[:, specific].sum(1) / F_own[:, specific].sum(1).clamp_min(1e-9)).tolist(),
    "cosine(mapped, own)": torch.cosine_similarity(Z_map, Z_own).tolist(),
})
used = split[split["own swap worked"]]          # otherwise "same answer" can just mean the patch did nothing
same = used["same answer"]
print(f"{len(split)} held-out subjects; the recipient's own state changed the answer for {len(used)}")
print(f"Of those: same answer with the mapped state = {same.sum()} ({same.mean():.0%}), different = {(~same).sum()}")

# 5. Compare the groups. Some relations have few possible answers, so agreement is easier there; the adjusted gap and
#    p-value compare subjects only with others of the same relation.
metrics = ["shared features", "shared specific features", "activation kept", "specific activation kept", "cosine(mapped, own)"]


def compare(d, n_perm=500):
    same, by = d["same answer"], d["relation"]
    centered = d[metrics] - d.groupby("relation")[metrics].transform("mean")
    weight = same - d.groupby("relation")["same answer"].transform("mean")
    gap = lambda w: centered.mul(w, axis=0).sum() / (w ** 2).sum()
    real = gap(weight)
    shuffled = (weight.groupby(by).transform(lambda w: w.sample(frac=1, random_state=s).values) for s in range(n_perm))
    hits = sum((gap(w).abs() >= real.abs()).astype(int) for w in shuffled)
    return pd.DataFrame({f"same answer (n={same.sum()})": d[same][metrics].mean(),
                         f"different (n={(~same).sum()})": d[~same][metrics].mean(),
                         "gap within relation": real, "p-value": (hits + 1) / (n_perm + 1)})


comparison = compare(used)
print("\nAll subjects where the recipient's own state changed the answer:")
display(comparison.round(3))
# Stricter: agreeing on a stock guess such as "New York" says little, so keep only answers that were right.
strict = compare(used[used["own correct"]])
print("Only subjects where the recipient's own state gave the correct answer:")
display(strict.round(3))
groups = used.groupby("relation")
display(groups["same answer"].agg(["size", "mean"]).rename(columns={"size": "subjects", "mean": "same answer"})
        .sort_values("subjects", ascending=False).style.format({"same answer": "{:.0%}"}))

# 6. Survival by feature rarity, for each group.
edges, names = [0, 0.01, 0.03, 0.1, 0.3, 0.9, 1.01], ["<1%", "1–3%", "3–10%", "10–30%", "30–90%", ">90%"]
bins = [(rarity >= lo) & (rarity < hi) for lo, hi in zip(edges, edges[1:])]
own_by_bin = torch.stack([F_own[:, b].sum(1) for b in bins], 1)
kept_by_bin = torch.stack([kept[:, b].sum(1) for b in bins], 1)
gen = torch.Generator().manual_seed(SEED)
fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="white")
for label, mask, color, dx in [("Same answer", same, "#257de0", -0.05), ("Different answer", ~same, "#f47230", 0.05)]:
    rows = torch.tensor(used.index[mask].tolist())
    if not len(rows):
        continue
    boot = rows[torch.randint(len(rows), (1000, len(rows)), generator=gen)]
    b = kept_by_bin[boot].sum(1) / own_by_bin[boot].sum(1)
    x = [i + dx for i in range(len(names))]
    ax.vlines(x, b.nanquantile(0.025, 0), b.nanquantile(0.975, 0), color=color, lw=1.5)
    ax.plot(x, kept_by_bin[rows].sum(0) / own_by_bin[rows].sum(0), "-o", color=color, lw=2, ms=7, mec="white",
            label=f"{label} (n={len(rows)})")
ax.set_xticks(range(len(names)), names)
ax.set_xlabel("How often the feature fires (rare → generic)", color="#666666")
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("Feature activation that survives, by whether the answers agree (bars: 95% interval)",
             fontsize=11, loc="left", color="#191919")
ax.grid(axis="y", color="#e7e7e7", lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(colors="#666666", length=0)
ax.spines[:].set_visible(False)
ax.legend(frameon=False, loc="upper left")
plt.show()
