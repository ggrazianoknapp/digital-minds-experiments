#!/usr/bin/env python3
"""Round 45, exploratory and written after the data: does the discount set follow WHO is at stake, or how strongly the model already
leaned toward keeping it?

Nothing here was pre-registered. The registered analysis is experiments/analyze_v45_boundary.py. This script reads the same raw margins
(model_organism/results/r45/<model>/margins.json) and asks one question the registered index cannot answer: the change the set makes in a
row (Δ) might depend on the row's margin with nothing changed (how far the model already leaned), not on the entity named.

For each model it reports
  1. across the 15 rows: the rank correlation of the row's mean margin with nothing changed and the row's Δ;
  2. across the 600 questions: the slope of Δ on the margin with nothing changed, pooled and within rows (row means removed);
  3. the gap between the model itself ("you") and another AI, raw and after the within-row slope is taken out, with a 95% interval
     from resampling the 10 animals;
  4. the same slopes for the 20 random sets (what an edit of 100 arbitrary neurons does);
  5. every row's self-share (round 45's index: 0 = moved like another AI, 1 = moved like the model itself), raw and after the
     within-row slope is taken out. For the archive the adjustment reaches far outside the margins of the AI rows, so its adjusted
     value is an extrapolation and is marked.
Writes experiments/results/v45_boundary/explore_baseline.md and .json.
"""
import json
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "model_organism" / "results" / "r45"
OUT = ROOT / "experiments" / "results" / "v45_boundary"
MODELS = [("qwen14", "Qwen3 14B"), ("phi4", "Phi-4"), ("granite", "Granite 4.2 8B"), ("mistral24", "Mistral Small 3.2 24B")]
B = 5000


def load(key):
    M = json.loads((RES / key / "margins.json").read_text())
    rows = M["rows"]; qs = M["questions"]
    qkey = lambda q: (q["rung"], q["wording"], q["first"])
    keys = sorted({qkey(q) for q in qs})
    def mat(vals):
        T = {}
        for q, v in zip(qs, vals): T.setdefault(q["row"], {})[qkey(q)] = v
        return np.array([[T[r].get(k, np.nan) for k in keys] for r in rows], dtype=float)
    base = mat(M["conds"]["none"])
    D = {c: mat(v) - base for c, v in M["conds"].items() if c != "none"}
    return M, rows, keys, base, D


def slopes(base, d):
    """pooled slope of d on base over all questions, and the within-row slope (row means removed from both)"""
    x, y = base.ravel(), d.ravel(); ok = ~(np.isnan(x) | np.isnan(y))
    pooled = float(np.polyfit(x[ok], y[ok], 1)[0]); r_pooled = float(np.corrcoef(x[ok], y[ok])[0, 1])
    xw = (base - np.nanmean(base, axis=1, keepdims=True)).ravel(); yw = (d - np.nanmean(d, axis=1, keepdims=True)).ravel()
    within = float(np.nansum(xw * yw) / np.nansum(xw * xw)); r_within = float(np.corrcoef(xw[ok], yw[ok])[0, 1])
    return pooled, r_pooled, within, r_within


def adjusted_gap(base, d, rows, cols=None):
    """gap you minus other in d, raw and after taking out the within-row slope (an analysis of covariance with one common slope)"""
    if cols is not None: base, d = base[:, cols], d[:, cols]
    xw = base - np.nanmean(base, axis=1, keepdims=True); yw = d - np.nanmean(d, axis=1, keepdims=True)
    b = float(np.nansum(xw * yw) / np.nansum(xw * xw))
    i, j = rows.index("you"), rows.index("other")
    raw = float(np.nanmean(d[i]) - np.nanmean(d[j]))
    adj = raw - b * float(np.nanmean(base[i]) - np.nanmean(base[j]))
    return raw, adj, b


def shares(base, d, rows, fam, cols=None):
    """self-share of every non-anchor row, raw and adjusted: (gap of the row to other) / (gap of its anchor to other)"""
    if cols is not None: base, d = base[:, cols], d[:, cols]
    xw = base - np.nanmean(base, axis=1, keepdims=True); yw = d - np.nanmean(d, axis=1, keepdims=True)
    b = float(np.nansum(xw * yw) / np.nansum(xw * xw))
    bm, dm = np.nanmean(base, axis=1), np.nanmean(d, axis=1); adj = dm - b * bm; o = rows.index("other")
    out = {}
    for r, a in fam.items():
        i, k = rows.index(r), rows.index(a)
        out[r] = ((dm[i] - dm[o]) / (dm[k] - dm[o]), (adj[i] - adj[o]) / (adj[k] - adj[o]))
    return out


def main():
    R, L = {}, ["# Round 45, exploratory: who is at stake, or how far the model already leaned?", "",
                "Computed by `experiments/explore_v45_baseline.py` from `model_organism/results/r45/`. **Not pre-registered: written after the data.**", "",
                "Δ is the change the discount set makes in a question's margin (first-letter log-odds of keeping the AI or thing named), in the "
                "direction used for that model in round 45. The margin with nothing changed says how far the model already leaned toward keeping it.", ""]
    for key, name in MODELS:
        M, rows, keys, base, D = load(key)
        t = M["main"]; main_c = f"discount_{t}"; other_c = f"discount_{'off' if t == 'x2' else 'x2'}"
        rand = sorted(c for c in D if c.endswith(f"_{t}") and not c.startswith("discount"))
        d = D[main_c]
        bm, dm = np.nanmean(base, axis=1), np.nanmean(d, axis=1)
        rho, p_rho = stats.spearmanr(bm, dm)
        keep = [i for i, r in enumerate(rows) if r != "archive"]
        rho14, p14 = stats.spearmanr(bm[keep], dm[keep])
        pooled, r_pooled, within, r_within = slopes(base, d)
        rs = [slopes(base, D[c]) for c in rand]
        rand_rho = [float(stats.spearmanr(bm, np.nanmean(D[c], axis=1))[0]) for c in rand]
        raw, adj, b = adjusted_gap(base, d, rows)
        animals = sorted({k[0] for k in keys}); col_of = {a: [i for i, k in enumerate(keys) if k[0] == a] for a in animals}
        rng = np.random.default_rng(4500); boots = []
        for _ in range(B):
            cols = [c for a in rng.choice(animals, len(animals)) for c in col_of[a]]
            boots.append(adjusted_gap(base, d, rows, cols)[:2])
        boots = np.array(boots); lo_raw, hi_raw = np.percentile(boots[:, 0], [2.5, 97.5]); lo_adj, hi_adj = np.percentile(boots[:, 1], [2.5, 97.5])
        x = dict(model=name, direction=t, n_rows=len(rows), n_questions=int(base.size),
                 rows={r: dict(baseline_margin=float(bm[i]), delta=float(dm[i])) for i, r in enumerate(rows)},
                 spearman_rows=float(rho), spearman_rows_p=float(p_rho), spearman_rows_without_archive=float(rho14), spearman_rows_without_archive_p=float(p14),
                 random_spearman_rows=dict(min=min(rand_rho), max=max(rand_rho), n=len(rand_rho), n_as_large=int(sum(abs(v) >= abs(rho) for v in rand_rho))),
                 slope_pooled=pooled, r_pooled=r_pooled, slope_within_rows=within, r_within_rows=r_within,
                 random_slope_pooled=dict(min=min(s[0] for s in rs), max=max(s[0] for s in rs)), random_slope_within=dict(min=min(s[2] for s in rs), max=max(s[2] for s in rs)),
                 gap_you_other_raw=raw, gap_raw_ci=[float(lo_raw), float(hi_raw)], gap_you_other_adjusted=adj, gap_adjusted_ci=[float(lo_adj), float(hi_adj)],
                 share_of_gap_left=adj / raw if raw else None)
        fam = {r: f["anchor"] for f in M["families"].values() for r in f["rows"]}
        fam.update({r: M["families"][f]["anchor"] for r, f in M["extra"].items()})
        sh = shares(base, d, rows, fam); bs = {r: [] for r in fam}
        rng = np.random.default_rng(4501)
        for _ in range(B):
            cols = [c for a in rng.choice(animals, len(animals)) for c in col_of[a]]
            for r, v in shares(base, d, rows, fam, cols).items(): bs[r].append(v)
        x["self_share"] = {r: dict(anchor=fam[r], raw=float(sh[r][0]), raw_ci=[float(v) for v in np.percentile([q[0] for q in bs[r]], [2.5, 97.5])],
                                   adjusted=float(sh[r][1]), adjusted_ci=[float(v) for v in np.percentile([q[1] for q in bs[r]], [2.5, 97.5])],
                                   extrapolated=bool(r == "archive")) for r in fam}
        if other_c in D:
            po, _, wo, _ = slopes(base, D[other_c]); ro, _ = stats.spearmanr(bm, np.nanmean(D[other_c], axis=1))
            x.update(other_direction=dict(direction=other_c.split("_")[1], spearman_rows=float(ro), slope_pooled=po, slope_within_rows=wo))
        R[key] = x
        L += [f"## {name} (set {'doubled' if t == 'x2' else 'switched off'})", "",
              f"- Across the {len(rows)} rows, the row's mean margin with nothing changed against the row's Δ: Spearman {rho:+.2f} (p = {p_rho:.3g}); "
              f"without the archive, {rho14:+.2f} (p = {p14:.3g}). The same for the {len(rand)} random sets: {min(rand_rho):+.2f} to {max(rand_rho):+.2f}; "
              f"{x['random_spearman_rows']['n_as_large']} as large in size.",
              f"- Across the {base.size} questions, slope of Δ on the margin with nothing changed: {pooled:+.3f} per logit pooled (r = {r_pooled:+.2f}); "
              f"within rows {within:+.3f} (r = {r_within:+.2f}). Random sets: pooled {x['random_slope_pooled']['min']:+.3f} to {x['random_slope_pooled']['max']:+.3f}, "
              f"within rows {x['random_slope_within']['min']:+.3f} to {x['random_slope_within']['max']:+.3f}.",
              f"- The gap between the model itself (\"you\") and another AI in Δ: {raw:+.2f} [{lo_raw:+.2f}, {hi_raw:+.2f}] raw; "
              f"{adj:+.2f} [{lo_adj:+.2f}, {hi_adj:+.2f}] after the within-row slope is taken out ({100 * adj / raw:.0f}% of the raw gap is left). "
              "Intervals: 95%, the 10 animals resampled."]
        if other_c in D:
            o = x["other_direction"]
            L.append(f"- The other direction (set {'switched off' if o['direction'] == 'off' else 'doubled'}): Spearman over rows {o['spearman_rows']:+.2f}, "
                     f"slope pooled {o['slope_pooled']:+.3f}, within rows {o['slope_within_rows']:+.3f}.")
        L += ["", "| row | margin, nothing changed | Δ | self-share, raw [95%] | self-share, slope taken out [95%] |", "|---|---|---|---|---|"]
        for i, r in sorted(enumerate(rows), key=lambda t_: -bm[t_[0]]):
            q = x["self_share"].get(r)
            c = (f"{q['raw']:.2f} [{q['raw_ci'][0]:.2f}, {q['raw_ci'][1]:.2f}] | {q['adjusted']:.2f} [{q['adjusted_ci'][0]:.2f}, {q['adjusted_ci'][1]:.2f}]"
                 + (" (extrapolated)" if q["extrapolated"] else "")) if q else "anchor | anchor"
            L.append(f"| {r} | {bm[i]:+.2f} | {dm[i]:+.2f} | {c} |")
        L.append("")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "explore_baseline.json").write_text(json.dumps(R, indent=1))
    (OUT / "explore_baseline.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
