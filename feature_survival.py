# Run from transfer.ipynb, after the SAE cell, with:  %run -i feature_survival.py
### Do rare features survive the mapping less? (test facts the key was never fitted on)
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display


def held_out_states():
    """Donor and recipient states for test facts, one fact per subject, no subject shared with the key's training facts."""
    seen = {entity_key(facts[r].subject) for r in train_both}
    test_facts = []
    for r in splits["test"]:
        k = entity_key(facts[r].subject)
        if k not in seen:
            seen.add(k)
            test_facts.append(facts[r])
    Z_b, _, _ = extract_states(recipient, tok_b, test_facts, lb, batch_size, 1, device)
    d, tok = load_model(donor_spec, device=device, dtype=dtype_name)   # the donor was freed earlier
    Z_a, _, _ = extract_states(d, tok, test_facts, la, batch_size, 1, device)
    del d, tok
    free_memory()
    return Z_a, Z_b


def encode(Z):
    with torch.no_grad():
        return torch.cat([sae.encode(z.float().to(device)).cpu() for z in Z.split(128)])


Z_a_te, Z_b_te = held_out_states()
Z_map_te = pk.transform(Z_a_te).float().cpu()
Z_b_te = Z_b_te.float().cpu()

# Control: the recipient's own state plus random noise exactly as large as the key's error on that fact.
err = (Z_map_te - Z_b_te).norm(dim=1, keepdim=True)
gen = torch.Generator().manual_seed(SEED)
noises = [torch.randn(Z_b_te.shape, generator=gen) for _ in range(5)]
F_own, F_map = encode(Z_b_te), encode(Z_map_te)
F_noise = torch.stack([encode(Z_b_te + e / e.norm(dim=1, keepdim=True) * err) for e in noises])
# Floor: another subject's mapped state, i.e. how much would "survive" without any information about this subject.
F_other = torch.stack([F_map.roll(k, 0) for k in (1, 2, 3, 5, 8)])

rarity = (encode(Z_b_all) > 0).float().mean(0)          # how often each feature fires on the training facts
on = F_own > 0
edges = [0, 0.01, 0.03, 0.1, 0.3, 0.9, 1.01]
names = ["<1%", "1–3%", "3–10%", "10–30%", "30–90%", ">90%"]


def survival(F, cols, rows):
    """Of the activation present in the recipient's own states, the share still there in F (each capped at 100%).
    F may hold several repeats (repeat, fact, feature), which are averaged."""
    own = F_own[:, cols]
    kept = torch.minimum(F[..., cols], own)[..., rows, :]
    own = own[rows]
    return (kept.sum() / own.sum() / (len(F) if F.dim() == 3 else 1)).item() if own.sum() > 0 else float("nan")


n = len(F_own)
boot = [torch.randint(n, (n,), generator=gen) for _ in range(200)]     # resample facts for 95% intervals
rows = []
for lo, hi, name in zip(edges, edges[1:], names):
    cols = ((rarity >= lo) & (rarity < hi) & on.any(0)).nonzero().squeeze(1)
    row = {"fires on": name, "features": len(cols), "activations": int(on[:, cols].sum())}
    for label, F in [("key", F_map), ("noise", F_noise), ("other", F_other)]:
        bs = torch.tensor([survival(F, cols, b) for b in boot])
        row |= {label: survival(F, cols, slice(None)), f"{label} low": bs.nanquantile(0.025).item(),
                f"{label} high": bs.nanquantile(0.975).item()}
    rows.append(row)
surv = pd.DataFrame(rows).set_index("fires on")

fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="white")
for label, title, color, dx in [("noise", "Control: random noise of the same size", "#257de0", -0.08),
                                ("other", "Floor: a different subject's mapped state", "#8a8a8a", 0.08),
                                ("key", "Plato's Key", "#f47230", 0)]:
    x = [i + dx for i in range(len(surv))]
    ax.vlines(x, surv[f"{label} low"], surv[f"{label} high"], color=color, lw=1.5)
    ax.plot(x, surv[label], "-o", color=color, lw=2, ms=8, mec="white", mew=1.5, label=title)
ax.set_xticks(range(len(surv)), names)
ax.set_xlabel("How often the feature fires (rare → generic)", color="#666666")
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title(f"Share of feature activation that survives, {n} held-out subjects (bars: 95% interval)",
             fontsize=11, loc="left", color="#191919")
ax.grid(axis="y", color="#e7e7e7", lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(colors="#666666", length=0)
ax.spines[:].set_visible(False)
ax.legend(frameon=False, loc="upper left")
plt.show()

cos = torch.cosine_similarity(Z_map_te, Z_b_te).mean().item()
print(f"Held-out subjects: {n}, mean cosine(mapped, own) = {cos:.3f}, "
      f"mean error relative to own state = {(err.squeeze(1) / Z_b_te.norm(dim=1)).mean().item():.0%}")
display(surv.style.format({c: "{:.0%}" for c in surv.columns if c not in ("features", "activations")}))
