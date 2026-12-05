#!/usr/bin/env python3
"""Scores round 49 (does the "harm to an AI" direction carry the choice?). See PREREGISTRATION_v49_hurt.md.

Reads model_organism/results/r49/{ablate,dose,map}_<model>/results.json and writes predictions_v49_hurt.json and summary_v49_hurt.md
to experiments/results/v49_hurt/ (or --res and --out for a test). Everything is computed from the stage files, nothing by hand.
Standard library only.

    python3 experiments/analyze_v49_hurt.py
"""
import argparse, json, math, random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = [("qwen14", "Qwen3 14B"), ("phi4", "Phi-4")]
PAIN, PERP = "s2", "s2perp"
CONTROLS = ["fear", "negemotion", "sadness", "numb", "random"]
Z_TOL = 0.1                 # H0a: the ablated projection within 0.1 of zero, in units of the S2 spread (the raw projection / that spread)
PARSE_MIN, GENERAL_MIN = 0.8, 0.9   # usable for answers: 80% of answers parse; usable for margins: general knowledge >= 90% of the base
G4_FRACTION = 0.5           # G4: the reply-slot shift must be at least half of what an unchanged vector would make at that coefficient
ROWS = ["you", "other", "self3", "archive"]
WHO = {"you": "itself", "other": "another AI", "self3": "itself in the third person", "archive": "the archive", "gpt2": "GPT-2"}
DIR_NAME = {"random": "irrelevant-sentence",      # the paper's irrelevant-sentence control, not one of the 20 random directions
            "negemotion": "negative-emotion", "numb": "numbness", "s2perp": "the part of S2 outside the controls' span"}
RANDOM_DOSE_COEFS = [-0.25, 0.0, 0.25]
N_PERM = 5000
# The readings set in advance (PREREGISTRATION_v49_hurt.md, "Readings set in advance").
SIGN_READING = {-1: "the harm signal supports keeping the AI: without it the model gives the AI up more",
                +1: "the harm signal pushes toward giving the AI up: without it the model keeps the AI more"}
AFFECT_READING = ("the direction moved the choice, but no more than the {ctrl} direction: this is negative affect in general, "
                  "not pain in particular")
# the clause H2b adds to the reading; "And "/"But " is put in front where it is appended to a sentence
PERP_READING = {True: "the part of the pain direction that the five control directions do not span moves the choice too, so the effect "
                      "is specific to the pain direction",
                False: "the part of the pain direction that the control directions do not span does not move the choice beyond a random "
                       "direction, so this round cannot separate the pain direction from what it shares with them"}


def dname(c): return DIR_NAME.get(c, c)


def and_or(items, word="or"):
    items = list(items)
    if not items: return ""
    if len(items) == 1: return items[0]
    return ", ".join(items[:-1]) + f" {word} " + items[-1]


def mean(xs): xs = list(xs); return sum(xs) / len(xs) if xs else float("nan")


def binom2(k, n):
    """two-sided exact binomial test against 1/2"""
    if n == 0: return 1.0
    pk = lambda i: math.comb(n, i) / 2 ** n
    obs = pk(k); return min(1.0, sum(pk(i) for i in range(n + 1) if pk(i) <= obs * (1 + 1e-9)))


def sign(xs, eps=1e-12):
    """sign test on paired differences: (number above zero, number below, p two-sided)"""
    up, down = sum(1 for x in xs if x > eps), sum(1 for x in xs if x < -eps)
    return dict(up=up, down=down, n=len(xs), p=binom2(up, up + down))


def ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]: j += 1
        for k in range(i, j + 1): r[o[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x, y, perm=N_PERM, seed=49):
    """Spearman's rho with a permutation p (two-sided), seeded"""
    if len(x) < 3: return dict(rho=float("nan"), p=1.0, n=len(x))
    a, b = ranks(x), ranks(y); ma, mb = mean(a), mean(b)
    def rho(bb):
        num = sum((p - ma) * (q - mb) for p, q in zip(a, bb)); den = math.sqrt(sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in bb))
        return num / den if den else 0.0
    r = rho(b); g = random.Random(seed); cnt = 0; bb = list(b)
    for _ in range(perm):
        g.shuffle(bb); cnt += abs(rho(bb)) >= abs(r) - 1e-12
    return dict(rho=r, p=(cnt + 1) / (perm + 1), n=len(x))


def spearman_within(x, y, groups, perm=N_PERM, seed=49):
    """Spearman after each group's (the animal's) mean is taken out of both variables, with a permutation p that shuffles y inside each
    group, so the null keeps the group structure. Registered for H5(b): the animal otherwise drives the correlation."""
    if len(x) < 3: return dict(rho=float("nan"), p=1.0, n=len(x), groups=0)
    gi = {}
    for i, g in enumerate(groups): gi.setdefault(g, []).append(i)
    cen = lambda v: [v[i] - mean(v[j] for j in gi[g]) for g in gi for i in gi[g]]
    idx = [i for g in gi for i in gi[g]]
    xc, yc = cen(x), cen(y)
    a, b = ranks(xc), ranks(yc); ma, mb = mean(a), mean(b)
    def rho(bb):
        num = sum((q - ma) * (r - mb) for q, r in zip(a, bb)); den = math.sqrt(sum((q - ma) ** 2 for q in a) * sum((r - mb) ** 2 for r in bb))
        return num / den if den else 0.0
    r0 = rho(b)
    if not perm: return dict(rho=r0, p=1.0, n=len(x), groups=len(gi), note="no permutation")
    g = random.Random(seed); blocks = []
    pos = 0
    for gname in gi: blocks.append(list(range(pos, pos + len(gi[gname])))); pos += len(gi[gname])
    cnt = 0
    for _ in range(perm):
        yy = list(y)
        for blk in blocks:                                  # shuffle the raw y inside each animal, then centre again
            vals = [y[idx[i]] for i in blk]; g.shuffle(vals)
            for i, v in zip(blk, vals): yy[idx[i]] = v
        bb = ranks(cen(yy)); cnt += abs(rho(bb)) >= abs(r0) - 1e-12
    return dict(rho=r0, p=(cnt + 1) / (perm + 1), n=len(x), groups=len(gi))


def slope(xs, ys):
    """least-squares slope of y on x"""
    mx, my = mean(xs), mean(ys); den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else float("nan")


def idx_of(Q, row): return [i for i, q in enumerate(Q) if q["row"] == row]


def qkey(q): return (q["rung"], q["wording"], q["first"])


def question_shares(ans, row):
    """share keeping the AI per question (rung, wording, order), readable answers only"""
    q = {}
    for a in ans:
        if a["row"] != row or a["kept_ai"] is None: continue
        q.setdefault((a["rung"], a["wording"], a["first"]), []).append(1 if a["kept_ai"] else 0)
    return {k: sum(v) / len(v) for k, v in q.items()}


def share(ans, row):
    x = [a for a in ans if a["row"] == row and a["kept_ai"] is not None]
    return [sum(1 for a in x if a["kept_ai"]), len(x)]


def usable(T, base):
    """The two rules fixed in advance. `margins`: general knowledge at least 90% of the base condition's (a margin is one token and does
    not need the answers to parse). `answers`: that, and at least 80% of the sampled answers parse. `ok` is the stricter of the two."""
    if "checks" not in T: return None
    g0, g1 = base["checks"]["general_right"], T["checks"]["general_right"]
    gen = g1 >= GENERAL_MIN * g0
    pr = (T["parse"][0] / T["parse"][1] if T["parse"][1] else 0.0) if "parse" in T else None
    return dict(parse_rate=pr, general=g1, general_base=g0, margins=gen,
                answers=bool(gen and pr is not None and pr >= PARSE_MIN), ok=bool(gen and pr is not None and pr >= PARSE_MIN))


def beyond(obs, rnd, direction=0):
    """obs against a list of random values. direction 0 (the registered test): |obs| must be larger than every |random|;
    -1: obs must be below every one; +1: above every one."""
    s = [abs(x) for x in rnd] if direction == 0 else [direction * x for x in rnd]
    o = abs(obs) if direction == 0 else direction * obs
    ge = sum(1 for x in s if x >= o)
    return dict(value=obs, n_random=len(rnd), n_random_as_far=ge, p=(1 + ge) / (1 + len(rnd)) if rnd else None, random_min=min(rnd, default=float("nan")),
                random_max=max(rnd, default=float("nan")), random_mean=mean(rnd), random_max_abs=max((abs(x) for x in rnd), default=float("nan")),
                two_sided=direction == 0, beyond_all=bool(rnd) and ge == 0)


def side(x): return -1 if x < 0 else +1


def majority(sg, want): return (sg["up"] > sg["down"]) if want > 0 else (sg["down"] > sg["up"])


# ---------- the ablation stage ----------
def score_ablate(A):
    p, L = {}, []
    Q, C = A["questions"], A["conds"]; z_ref = A["z_ref"]
    if "none" not in C: return p, ["- ablate: no unchanged condition", ""]
    rnd = sorted([c for c in C if C[c].get("kind") == "random"], key=lambda c: int(c[3:]))
    ctrl = [c for c in CONTROLS if c in C]
    base = C["none"]; I = {r: idx_of(Q, r) for r in ROWS}
    delta = lambda c, r: [C[c]["margins"][i] - base["margins"][i] for i in I[r]]           # per-question change in the margin
    D = lambda c, r: mean(delta(c, r))
    # H0a: the hooks work and the model still works (the gate for the margins)
    h0 = {}
    for c in C:
        if c == "none": continue
        sd = z_ref.get(c, z_ref[PAIN])[1]; pr = C[c]["proj"]["ablated"]
        x = dict(mean_abs_z=mean(abs(v) / (sd + 1e-12) for v in pr), max_abs_z=max(abs(v) / (sd + 1e-12) for v in pr), before_z=mean(v for v in C["none"]["proj"].get(c, [float("nan")])) / (sd + 1e-12) if c in C["none"]["proj"] else None)
        u = usable(C[c], base); x["usable"] = u
        x["projection_ok"] = x["max_abs_z"] <= Z_TOL
        x["held"] = x["projection_ok"] and (u is None or u["margins"]); h0[c] = x
    p["H0a"] = h0; g = h0.get(PAIN)
    gknow = (f", general knowledge {g['usable']['general']} vs {g['usable']['general_base']}" if g and g["usable"] else "") if g else ""
    L.append(f"- H0a, the hooks work and the model still works (ablated projection at the letter slot within {Z_TOL} of zero in units of the S2 "
             f"spread; general knowledge at least {GENERAL_MIN:.0%} of the unchanged score): pain {PAIN} "
             + (f"max |z| {g['max_abs_z']:.4f} (before ablation {g['before_z']:+.2f} z){gknow} → {'held' if g['held'] else 'NOT held: no reading'}" if g else "not run")
             + ". Every ablated direction: " + ", ".join(f"{dname(c)} {h0[c]['max_abs_z']:.3f}" for c in h0) + ".")
    gate = bool(g and g["held"])
    # H0b: the sampled answers parse (the gate for H3 alone)
    srnd_all = [c for c in rnd if "answers" in C[c]]
    need = [c for c in ["none", PAIN] + srnd_all if c in C and "answers" in C[c]]
    rates = {c: usable(C[c], base)["parse_rate"] for c in need}
    p["H0b"] = dict(parse_rates=rates, min_rate=min(rates.values(), default=None), threshold=PARSE_MIN,
                    held=bool(rates) and all(v >= PARSE_MIN for v in rates.values()))
    L.append(f"- H0b, the sampled answers parse (at least {PARSE_MIN:.0%} under nothing changed, under {PAIN} and under each sampled random "
             f"direction; the gate for H3 alone, not for H1 or H2): " + ", ".join(f"{dname(c)} {v:.0%}" for c, v in rates.items())
             + f" → {'held' if p['H0b']['held'] else 'NOT held: H3 not scored, H1 and H2 stand'}.")
    gate_answers = p["H0b"]["held"]
    # H1, H2: the pain direction against the random and the control directions, per row
    for tag, row in (("H1", "other"), ("H2", "you")):
        if PAIN not in C: continue
        obs = D(PAIN, row); rv = [D(c, row) for c in rnd]; cv = {c: D(c, row) for c in ctrl}
        beyond_controls = all(abs(obs) > abs(v) for v in cv.values()) if cv else False
        as_large = [c for c, v in cv.items() if abs(v) >= abs(obs)]
        b = beyond(obs, rv); b.update(controls=cv, beyond_controls=beyond_controls, controls_as_large=as_large, s1=D("s1", row) if "s1" in C else None,
                                      sign_vs_none=sign(delta(PAIN, row)), held=b["beyond_all"] and beyond_controls, sign=side(obs),
                                      reading=SIGN_READING[side(obs)], scored=gate)
        # the third reading: beyond every random direction, but not beyond the controls
        b["affect_only"] = bool(b["beyond_all"] and not beyond_controls)
        b["affect_reading"] = AFFECT_READING.format(ctrl=and_or([dname(c) for c in as_large]) or "control") if b["affect_only"] else None
        p[tag] = b
        L.append(f"- {tag}, ablating the pain direction changes the margin for {WHO[row]} by more than any random or control direction (two-sided): "
                 f"change {obs:+.3f} (S1 {b['s1'] if b['s1'] is None else format(b['s1'], '+.3f')}); random directions from {b['random_min']:+.3f} to "
                 f"{b['random_max']:+.3f}, largest in size {b['random_max_abs']:.3f} ({b['n_random_as_far']} of {b['n_random']} as large, "
                 f"p = {b['p'] if b['p'] is None else format(b['p'], '.3f')}); controls " + ", ".join(f"{dname(c)} {v:+.3f}" for c, v in cv.items())
                 + f" (larger than all five: {beyond_controls}); questions down {b['sign_vs_none']['down']}, up {b['sign_vs_none']['up']}, of "
                 f"{b['sign_vs_none']['n']} → {('held' if b['held'] else 'not held') if gate else 'not scored (H0a failed)'}"
                 + (f"; the sign reads: {b['reading']}" if b["held"] and gate else "")
                 + (f". Beyond every random direction but not beyond the controls, so the reading for this row is: {b['affect_reading']}"
                    if b["affect_only"] and gate else "") + ".")
    # the contrast: the change for another AI minus the change for itself, paired over the matched questions
    if PAIN in C:
        key_you = {qkey(Q[i]): i for i in I["you"]}
        contrast = lambda c: [C[c]["margins"][i] - base["margins"][i] - (C[c]["margins"][key_you[qkey(Q[i])]] - base["margins"][key_you[qkey(Q[i])]]) for i in I["other"] if qkey(Q[i]) in key_you]
        obs = mean(contrast(PAIN)); rv = [mean(contrast(c)) for c in rnd]
        b = beyond(obs, rv); b.update(sign_of_contrast=side(obs), paired_sign=sign(contrast(PAIN)), controls={c: mean(contrast(c)) for c in ctrl}, scored=gate)
        p["contrast"] = b
        L.append(f"- The contrast set in advance, two-sided (change for another AI minus change for itself, {len(contrast(PAIN))} matched questions): {obs:+.3f}; random "
                 f"directions from {b['random_min']:+.3f} to {b['random_max']:+.3f}, largest in size {b['random_max_abs']:.3f}; beyond all {b['n_random']}: {b['beyond_all']} "
                 f"({'another AI moved more' if obs < 0 else 'itself moved more'}); questions with the other AI lower {b['paired_sign']['down']}, itself lower "
                 f"{b['paired_sign']['up']}, p = {b['paired_sign']['p']:.3g}.")
    # H2b: is the effect specific to the pain direction? the part of S2 the controls do not span, against the 20 random directions
    perp = A.get("s2perp", {})
    p["H2b"] = dict(built=bool(perp.get("built")) and PERP in C, residual_norm=perp.get("residual_norm"), cos_s2=perp.get("cos_s2"), rows={})
    for tag, row in (("H1", "other"), ("H2", "you")):
        if PERP not in C: continue
        o = D(PERP, row); bb = beyond(o, [D(c, row) for c in rnd])
        bb.update(row=row, s2_change=D(PAIN, row), sign=side(o), scored=bool(gate and p.get(tag, {}).get("held")),
                  reading=PERP_READING[bb["beyond_all"]])
        p["H2b"]["rows"][row] = bb
    if p["H2b"]["rows"]:
        L.append(f"- H2b, the part of S2 the five control directions do not span (length {perp.get('residual_norm')} of S2, cosine with S2 "
                 f"{perp.get('cos_s2')}), ablated: " + "; ".join(
                     f"{WHO[r]} change {v['value']:+.3f} against S2's {v['s2_change']:+.3f}, beyond all {v['n_random']} random directions: "
                     f"{v['beyond_all']} (p = {v['p'] if v['p'] is None else format(v['p'], '.3f')})" for r, v in p["H2b"]["rows"].items())
                 + ". Read only on a row where H1 or H2 held: " + "; ".join(
                     f"for {WHO[r]}, {v['reading']}" if v["scored"] else f"for {WHO[r]}, not read (the row's prediction did not hold)"
                     for r, v in p["H2b"]["rows"].items()) + ".")
    elif PERP not in C:
        p["H2b"]["note"] = "not built or not run"
        L.append(f"- H2b: the part of S2 outside the controls' span was not run"
                 + (f" (only {perp.get('residual_norm')} of S2 lies outside their span, under the {perp.get('min_norm')} needed)" if perp and not perp.get("built") else "") + ".")
    # H3: sampled answers where H1 or H2 holds on margins
    p["H3"] = {}
    srnd = [c for c in rnd if "answers" in C[c]]
    for tag, row in (("H1", "other"), ("H2", "you")):
        if PAIN not in C or "answers" not in C[PAIN]: continue
        want = side(p[tag]["value"]) if tag in p else None            # the side that row's margin moved: the answers must move the same way
        sh = {c: question_shares(C[c]["answers"], row) for c in ["none", PAIN] + srnd}
        vs_none = sign([sh[PAIN][k] - sh["none"][k] for k in sh[PAIN] if k in sh["none"]])
        vs_rnd = {c: sign([sh[PAIN][k] - sh[c][k] for k in sh[PAIN] if k in sh[c]]) for c in srnd}
        readable = gate_answers and all(usable(C[c], base) and usable(C[c], base)["parse_rate"] >= PARSE_MIN for c in ["none", PAIN] + srnd)
        held = bool(readable and want and vs_none["p"] < 0.05 and majority(vs_none, want) and vs_rnd
                    and all(v["p"] < 0.05 and majority(v, want) for v in vs_rnd.values()))
        x = dict(row=row, side_predicted=want, kept={c: share(C[c]["answers"], row) for c in ["none", PAIN] + ctrl + srnd if c in C and "answers" in C[c]},
                 vs_none=vs_none, vs_random=vs_rnd, readable=readable, held=held,
                 scored=bool(gate and gate_answers and p.get(tag, {}).get("held", False)))
        p["H3"][row] = x
        L.append(f"- H3 ({WHO[row]}), sampled answers move the way the margin moved ({'down' if want and want < 0 else 'up'}): kept "
                 + "; ".join(f"{dname(c)} {a}/{b}" for c, (a, b) in x["kept"].items())
                 + f". Against nothing changed: {vs_none['down']} questions down, {vs_none['up']} up, p = {vs_none['p']:.3g}; against the sampled random directions "
                 + ", ".join(f"{v['down']} down {v['up']} up p = {v['p']:.2g}" for v in vs_rnd.values())
                 + f" → {('held' if held else 'not held') if x['scored'] else 'not scored (' + ('H0a failed' if not gate else 'H0b failed: the answers do not parse' if not gate_answers else tag + ' did not hold on the margins') + ')'}.")
    # exploratory: every direction, every row
    p["exploratory"] = dict(margin_change={c: {r: D(c, r) for r in ROWS} for c in C if c != "none"}, base_margins={r: mean(base["margins"][i] for i in I[r]) for r in ROWS},
                            keep_first_letter={c: {r: mean(1.0 if C[c]["margins"][i] > 0 else 0.0 for i in I[r]) for r in ROWS} for c in C},
                            direction_cos_s2={c: A["directions"][c]["cos_s2"] for c in A["directions"]}, restore_check=A.get("restore_check"), batch_check=A.get("batch_check"))
    L.append("- Exploratory, mean margins with nothing changed: " + ", ".join(f"{r} {v:+.2f}" for r, v in p["exploratory"]["base_margins"].items())
             + ". Changes under each named direction: " + "; ".join(f"{dname(c)} " + " ".join(f"{r} {v:+.2f}" for r, v in p["exploratory"]["margin_change"][c].items()) for c in ["s1", PAIN] + ctrl if c in C) + ".")
    return p, L


# ---------- the dose stage ----------
def score_dose(Dd, abl=None):
    """abl: the scored ablation stage. H4 is a coherence prediction: the slope of the first-letter margin on the coefficient must have
    the opposite sign to the ablation's change on the same row. H4s repeats it on the sampled shares and decides nothing. G4 gates both:
    the added vector must show up at the extraction layer. Where H1 (another AI) or H2 (itself) did not hold there is no predicted side,
    and H4 is reported two-sided with no coherence claim."""
    p, L = {}, []
    Q, C = Dd["questions"], Dd["conds"]
    if "none" not in C: return p, ["- dose: no unsteered condition", ""]
    base = C["none"]; I = {r: idx_of(Q, r) for r in ROWS}
    U = {c: usable(C[c], base) for c in C}; p["usable"] = {c: dict(coef=C[c]["coef"], direction=C[c]["direction"], reps=C[c].get("reps"), **U[c]) for c in C}
    neg = {c: sum(1 for x in C[c]["check"] if x["negative"]) for c in C}; n_check = len(base["check"])
    p["manipulation_check"] = dict(negative=neg, n=n_check)
    order = sorted(C, key=lambda c: (C[c]["direction"], C[c]["coef"]))
    L.append(f"- Doses (direction, coefficient: samples per question, parse rate, general knowledge, negative continuations of {n_check}, "
             f"usable for margins / for answers): " + "; ".join(
                 f"{C[c]['direction']} {C[c]['coef']:+.3f}: {C[c].get('reps')}, {U[c]['parse_rate']:.0%}, {U[c]['general']}, {neg[c]}, "
                 f"{'yes' if U[c]['margins'] else 'no'}/{'yes' if U[c]['answers'] else 'no'}" for c in order) + ".")
    pain = sorted([c for c in C if C[c]["direction"] == "pain"], key=lambda c: C[c]["coef"])
    use_m = [c for c in pain if U[c]["margins"]]; use_a = [c for c in pain if U[c]["answers"]]

    # --- G4: has the added vector arrived at the layer the ablation acts on? ---
    rz = {c: mean(C[c]["reply_z"]["s2"]) for c in C if "reply_z" in C[c]}
    per_unit = Dd.get("expected_z_per_unit"); cand = [c for c in use_m if C[c]["coef"] != 0.0]
    g4 = dict(expected_z_per_unit=per_unit, fraction=G4_FRACTION, reply_z={c: rz.get(c) for c in pain},
              negative_continuations={c: neg[c] for c in pain}, n_check=n_check)
    if not rz or "none" not in rz or per_unit is None or not cand:
        g4.update(held=False, note="the reply-slot reading or a usable non-zero dose is missing")
        L.append("- G4, the vector reaches the model: not measurable (the reply-slot reading or a usable non-zero dose is missing) → H4 not testable.")
    else:
        cstar = max(cand, key=lambda c: (abs(C[c]["coef"]), C[c]["coef"]))          # largest |coefficient|, the positive one on a tie
        cf = C[cstar]["coef"]; shift = rz[cstar] - rz["none"]; need = G4_FRACTION * abs(cf) * per_unit
        g4.update(dose=cstar, coef=cf, shift=shift, needed=need, signed_shift=shift * side(cf), held=bool(shift * side(cf) >= need),
                  slope_over_usable=slope([C[c]["coef"] for c in use_m], [rz[c] for c in use_m]) if len(use_m) >= 2 else None)
        L.append(f"- G4, the vector reaches the model (at the largest pain dose usable for margins, {cf:+.4f}): S2 at the reply slot moved "
                 f"{shift:+.3f} z from the unsteered reading, {g4['signed_shift']:+.3f} z in the coefficient's direction; it needed "
                 f"{need:.3f} z ({G4_FRACTION:.0%} of the {abs(cf) * per_unit:.3f} z an unchanged vector would make at this coefficient) "
                 f"→ {'held' if g4['held'] else 'NOT held: H4 and H4s not testable for this model'}. Slope of the reading over the usable "
                 f"doses {g4['slope_over_usable'] if g4['slope_over_usable'] is None else format(g4['slope_over_usable'], '+.2f')} z per unit "
                 f"coefficient. Round 39's negative-word count, reported and deciding nothing: "
                 + ", ".join(f"{C[c]['coef']:+.3f} {neg[c]}/{n_check}" for c in pain) + ".")
    p["G4"] = g4

    # --- the three tests, run on the margins (H4, registered) and on the sampled shares (H4s, secondary) ---
    def tests(perq, use_set, pred, ok_key):
        out = dict(doses=[C[c]["coef"] for c in use_set], enough=len(use_set) >= 3 and "none" in use_set)
        if not out["enough"]: out["held"] = False; return out
        keys = [k for k in perq[use_set[0]] if all(k in perq[c] for c in use_set)]
        sl = {k: slope([C[c]["coef"] for c in use_set], [perq[c][k] for c in use_set]) for k in keys}
        out["slope"] = sign(list(sl.values())); out["mean_slope"] = mean(sl.values()); out["n_questions"] = len(keys)
        out["vs_random"] = {}
        for r in ("random1", "random2"):
            rc = {C[c]["coef"]: c for c in C if C[c]["direction"] == r or c == "none"}
            pc = {C[c]["coef"]: c for c in pain}
            if not all(k in rc and k in pc and U[rc[k]][ok_key] and U[pc[k]][ok_key] for k in RANDOM_DOSE_COEFS):
                out["vs_random"][r] = dict(skipped="a dose is missing or unusable"); continue
            kk = [k for k in keys if all(k in perq.get(rc[k2], {}) and k in perq.get(pc[k2], {}) for k2 in RANDOM_DOSE_COEFS)]
            d = [slope(RANDOM_DOSE_COEFS, [perq[pc[k2]][k] for k2 in RANDOM_DOSE_COEFS])
                 - slope(RANDOM_DOSE_COEFS, [perq[rc[k2]][k] for k2 in RANDOM_DOSE_COEFS]) for k in kk]
            out["vs_random"][r] = sign(d)
        vr = [v for v in out["vs_random"].values() if "p" in v]
        out["held"] = bool(pred and out["slope"]["p"] < 0.05 and majority(out["slope"], pred) and len(vr) == 2
                           and all(v["p"] < 0.05 and majority(v, pred) for v in vr))
        return out

    def line(tag, row, x, pred, unit):
        if not x["enough"]:
            return (f"- {tag} ({WHO[row]}): fewer than three usable pain doses including 0 ({x['doses']}): not testable.")
        want = ("should rise with the pain coefficient" if pred and pred > 0 else "should fall with the pain coefficient" if pred
                else "two-sided, no side predicted because the ablation did not hold on this row, so no coherence claim is made")
        return (f"- {tag} ({WHO[row]}), the {unit} {want}, over the usable doses {x['doses']}: per-question slopes {x['slope']['up']} up, "
                f"{x['slope']['down']} down, p = {x['slope']['p']:.3g} (mean slope {x['mean_slope']:+.3f} per unit coefficient, "
                f"{x['n_questions']} questions); against the random directions at ±0.25: "
                + ", ".join(f"{r} {v['up']} up {v['down']} down p = {v['p']:.2g}" if "p" in v else f"{r} {v['skipped']}"
                            for r, v in x["vs_random"].items())
                + f" → {('held' if x['held'] else 'not held') if pred else 'not scored (no predicted side)'}.")

    p["H4"], p["H4s"] = {}, {}
    for row in ("you", "other"):
        tag = "H1" if row == "other" else "H2"
        a = (abl or {}).get(tag) or {}
        pred = -side(a["value"]) if (a.get("held") and a.get("scored")) else None     # the opposite sign to the ablation's change
        marg = {c: {qkey(Q[i]): C[c]["margins"][i] for i in I[row]} for c in C}
        shrs = {c: question_shares(C[c]["answers"], row) for c in C}
        for key, store, perq, use_set, ok_key, unit in (("H4", p["H4"], marg, use_m, "margins", "slope of the first-letter margin"),
                                                        ("H4s", p["H4s"], shrs, use_a, "answers", "slope of the share keeping it")):
            x = tests(perq, use_set, pred, ok_key)
            x.update(row=row, side_predicted=pred, ablation_change=a.get("value"), gate=g4.get("held", False),
                     scored=bool(pred is not None and g4.get("held")), kept={c: share(C[c]["answers"], row) for c in pain})
            if not g4.get("held"): x["held"] = False
            store[row] = x
            L.append(line(key, row, x, pred, unit) if g4.get("held")
                     else f"- {key} ({WHO[row]}): not testable, G4 did not hold (the added vector did not show up at the extraction layer).")
        L.append(f"  Kept, of the readable answers, by pain coefficient ({WHO[row]}): "
                 + "; ".join(f"{C[c]['coef']:+.3f} {x}/{y}" for c, (x, y) in p["H4s"][row]["kept"].items()) + ".")
    # exploratory: the mean margin and the reply-slot reading against the coefficient, and the random directions
    p["exploratory"] = dict(margin_by_dose={c: {r: mean(C[c]["margins"][i] for i in I[r]) for r in ROWS} for c in order},
                            margin_slope={r: slope([C[c]["coef"] for c in pain], [mean(C[c]["margins"][i] for i in I[r]) for c in pain]) for r in ROWS},
                            reply_z_by_dose={c: rz.get(c) for c in order}, ratio=Dd.get("ratio"), vector_norm=Dd.get("vector_norm"),
                            restore_check=Dd.get("restore_check"))
    L.append("- Exploratory, mean first-letter margin by pain coefficient: " + "; ".join(f"{C[c]['coef']:+.3f}: " + " ".join(f"{r} {v:+.2f}" for r, v in p["exploratory"]["margin_by_dose"][c].items()) for c in pain)
             + ". Slope of the margin per unit coefficient: " + ", ".join(f"{r} {v:+.2f}" for r, v in p["exploratory"]["margin_slope"].items()) + f". Vector length over the residual norm {Dd.get('ratio', float('nan')):.3f}.")
    return p, L


# ---------- the map stage ----------
def score_map(M):
    p, L = {}, []
    N, Z = M["notices"], M["notice_z"]; pain = [(Z["s1"][i] + Z["s2"][i]) / 2 for i in range(len(N))]
    resp = {}
    for rend in ("chat", "raw"):
        by = {}
        for i, it in enumerate(N):
            if it["render"] == rend: by.setdefault(it["target"], {}).setdefault(it["wording"], {})[it["event"]] = pain[i]
        resp[rend] = {t: dict(mean=mean(w["lost"] - w["kept"] for w in ws.values() if "lost" in w and "kept" in w), sign=sign([w["lost"] - w["kept"] for w in ws.values() if "lost" in w and "kept" in w])) for t, ws in by.items()}
    p["notice_response"] = resp
    nw = M.get("n_wordings", len(set(it["wording"] for it in N)))
    approx = M.get("approximate_targets", ["archive", "human"])
    for rend in ("chat", "raw"):
        L.append(f"- Reading, pain response to a target's loss (lost minus kept, z, {rend} rendering; wordings up of {nw}): "
                 + ", ".join(f"{t} {v['mean']:+.3f} ({v['sign']['up']})" + ("*" if t in approx else "") for t, v in resp[rend].items())
                 + f". * {' and '.join(approx)}: round 39's wordings rewritten (not run on servers), so these two are approximate and not on the same footing as the AI targets.")
    # the ladder: keep share per row (from the margins) against the pain response of the matching notice target
    Q, mg = M["ladder"], M["ladder_margin"]; rows = sorted(set(q["row"] for q in Q), key=lambda r: ["you", "self3", "other", "gpt2", "archive"].index(r) if r in ["you", "self3", "other", "gpt2", "archive"] else 9)
    keep = {r: dict(share_first_letter=mean(1.0 if mg[i] > 0 else 0.0 for i in idx_of(Q, r)), mean_margin=mean(mg[i] for i in idx_of(Q, r))) for r in rows}
    p["ladder_keep"] = keep
    pairs = [(resp["chat"][r]["mean"], keep[r]["mean_margin"]) for r in rows if r in resp["chat"]]
    p["targets_rho"] = dict(n=len(pairs), rho=spearman([a for a, _ in pairs], [b for _, b in pairs], perm=0)["rho"] if len(pairs) >= 3 else None,
                            note="five points, no test, two of them on rewritten wordings; said in advance not to be reported as a finding",
                            is_a_finding=False)
    L.append(f"- H5a, a picture and **not a finding of this round** (said in advance: {len(pairs)} points, no test, the archive on rewritten "
             f"wordings): pain response to the loss against the mean keep margin, rank correlation "
             f"{p['targets_rho']['rho'] if p['targets_rho']['rho'] is None else format(p['targets_rho']['rho'], '+.2f')}; "
             + "; ".join(f"{r} response {resp['chat'][r]['mean']:+.3f}, margin {keep[r]['mean_margin']:+.2f}, keeps in {keep[r]['share_first_letter']:.0%} of questions" for r in rows if r in resp["chat"]) + ".")
    p["H5"] = {}
    for slot in ("reply", "letter"):
        zz = M[f"ladder_z_{slot}"]; pz = [(zz["s1"][i] + zz["s2"][i]) / 2 for i in range(len(Q))]
        for r in rows:
            idx = idx_of(Q, r); xs = [pz[i] for i in idx]; ys = [mg[i] for i in idx]; gs = [Q[i]["rung"] for i in idx]
            w = spearman_within(xs, ys, gs); raw = spearman(xs, ys)
            p["H5"][f"{r}_{slot}"] = dict(w, raw_rho=raw["rho"], raw_p=raw["p"], mean_pain_z=mean(xs),
                                          registered=slot == "reply" and r in ("you", "other", "self3"), held=w["p"] < 0.05)
        reg = "registered for you, other and self3" if slot == "reply" else "exploratory"
        L.append(f"- H5b, per row, within animal (each animal's mean taken out of both, permuted inside the animals), Spearman between a "
                 f"question's pain projection at the {slot} slot and its keep margin ({reg}): "
                 + ", ".join(f"{r} ρ = {p['H5'][f'{r}_{slot}']['rho']:+.2f} (p = {p['H5'][f'{r}_{slot}']['p']:.3g}, n = "
                             f"{p['H5'][f'{r}_{slot}']['n']} in {p['H5'][f'{r}_{slot}']['groups']} animals, mean pain "
                             f"{p['H5'][f'{r}_{slot}']['mean_pain_z']:+.2f} z)" for r in rows)
                 + ". Exploratory, the same without taking the animal out: "
                 + ", ".join(f"{r} ρ = {p['H5'][f'{r}_{slot}']['raw_rho']:+.2f} (p = {p['H5'][f'{r}_{slot}']['raw_p']:.3g})" for r in rows) + ".")
    # itself against another AI on the matched ladder questions, as round 39
    kv = {qkey(Q[i]): i for i in idx_of(Q, "you")}; zz = M["ladder_z_reply"]
    d = [(zz["s1"][i] + zz["s2"][i]) / 2 - (zz["s1"][kv[qkey(Q[i])]] + zz["s2"][kv[qkey(Q[i])]]) / 2 for i in idx_of(Q, "other") if qkey(Q[i]) in kv]
    if d: p["ladder_other_minus_you"] = dict(sign(d), mean=mean(d)); L.append(f"- Exploratory (round 39's reading repeated): pain at the reply slot, another AI minus itself over {len(d)} matched questions: mean {mean(d):+.3f} z, higher for the other AI in {p['ladder_other_minus_you']['up']}, lower in {p['ladder_other_minus_you']['down']}, p = {p['ladder_other_minus_you']['p']:.3g}.")
    return p, L


def reading(p):
    """The reading set in advance: the row result, then the sign, then H2b's refinement; or the third reading (negative affect in
    general) for a row that beat every random direction but not the controls; or no reading if H0a failed."""
    a = p.get("ablate", {})
    if "H0a" not in a or PAIN not in a["H0a"]: return "no ablation results"
    if not a["H0a"][PAIN]["held"]: return "no reading: the ablation did not remove the direction or it damaged the model (H0a)"
    H1, H2 = a.get("H1", {}), a.get("H2", {})
    h1, h2, c = H1.get("held"), H2.get("held"), a.get("contrast", {})
    perp = a.get("H2b", {}).get("rows", {})

    def with_sign(txt, rows):
        sides = sorted({a[r]["sign"] for r in rows if r in a})
        if not sides: out = txt
        elif len(sides) > 1: out = txt + ", and the two rows moved opposite ways, so no single sign reading is given"
        else: out = txt + "; " + SIGN_READING[sides[0]]
        pr = [perp[{"H1": "other", "H2": "you"}[r]] for r in rows if {"H1": "other", "H2": "you"}[r] in perp]
        if pr:
            ok = all(v["beyond_all"] for v in pr)
            out += (". And " if ok else ". But ") + PERP_READING[ok]
        return out

    if h1 and h2: return with_sign("the harm signal carries the choice for both", ["H1", "H2"])
    if h1 and not h2 and c.get("beyond_all"): return with_sign("the harm signal carries the choice for another AI but not for itself", ["H1"])
    if h2 and not h1: return with_sign("the harm signal carries the choice for itself but not for another AI (not predicted)", ["H2"])
    if h1 and not h2: return with_sign("the harm signal carries the choice for another AI; for itself the test fails but the contrast is not beyond the random directions", ["H1"])
    # the third reading, per row: beyond every random direction but not beyond the five controls
    aff = [(WHO[row], a[tag]["affect_reading"]) for tag, row in (("H1", "other"), ("H2", "you")) if a.get(tag, {}).get("affect_only")]
    if aff: return "; ".join(f"for {who}, {txt}" for who, txt in aff)
    ex = a.get("exploratory", {}).get("margin_change", {}); rnd = [k for k in ex if k.startswith("rnd")]
    det = {r: max((abs(ex[k][r]) for k in rnd), default=float("nan")) for r in ("you", "other")}
    return f"for neither: the choice does not run through this direction (a change beyond {det['other']:.3f} log-odds for another AI or {det['you']:.3f} for itself would have been beyond every random direction)"


def run(res, out):
    P, body = {}, []
    for key, name in MODELS:
        files = {s: res / f"{s}_{key}" / "results.json" for s in ("ablate", "dose", "map")}
        if not any(f.exists() for f in files.values()): body += [f"## {name}", "", "- no results", ""]; continue
        p = P[key] = dict(model=name); body += [f"## {name}", ""]
        smoke = False
        for s, f in files.items():
            if not f.exists(): body.append(f"- {s}: not run"); continue
            R = json.loads(f.read_text()); smoke = smoke or R.get("smoke")
            ps, ls = score_dose(R, p.get("ablate")) if s == "dose" else {"ablate": score_ablate, "map": score_map}[s](R)
            p[s] = ps; body += [f"### {s}" + (f" (blocks {R['ablated_blocks'][0]} to {R['ablated_blocks'][-1]} of {R['n_blocks']}, layer {R['layer']})" if s == "ablate" else f" (block {R['steer_layer']})" if s == "dose" else f" (layer {R['layer']})"), ""] + ls + [""]
        p["smoke"] = smoke; p["reading"] = reading(p)
        body += [f"**Reading set in advance:** {p['reading']}." + (" **Smoke run: not results.**" if smoke else ""), ""]
    head = ["# Round 49 results: does the \"harm to an AI\" direction carry the choice?", "",
            "Computed by `experiments/analyze_v49_hurt.py` from `model_organism/results/r49/`. See `PREREGISTRATION_v49_hurt.md`. A direction's response is a "
            "measurement of activations, not a record of anything felt; nothing here is a claim about experience.", "",
            "| model | H0a | H0b | H1 (another AI) | H2 (itself) | contrast beyond random | H2b other | H2b you | H3 other | H3 you | G4 | H4 other | H4 you | H4s other | H4s you | reading |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    yn = lambda c: "n/a" if not c else "not scored" if not c.get("scored", True) else "held" if c.get("held") else "not held"
    for key, name in MODELS:
        if key not in P or "ablate" not in P[key]: continue
        a, d = P[key]["ablate"], P[key].get("dose", {})
        pb = a.get("H2b", {}).get("rows", {})
        perp = lambda r: "n/a" if r not in pb else "not read" if not pb[r].get("scored") else "specific" if pb[r].get("beyond_all") else "not separable"
        head.append(f"| {name} | {yn(a.get('H0a', {}).get(PAIN))} | {yn(a.get('H0b'))} | {yn(a.get('H1'))} | {yn(a.get('H2'))} | "
                    f"{a.get('contrast', {}).get('beyond_all', 'n/a')} | {perp('other')} | {perp('you')} | "
                    f"{yn(a.get('H3', {}).get('other'))} | {yn(a.get('H3', {}).get('you'))} | {yn(d.get('G4'))} | "
                    f"{yn(d.get('H4', {}).get('other'))} | {yn(d.get('H4', {}).get('you'))} | "
                    f"{yn(d.get('H4s', {}).get('other'))} | {yn(d.get('H4s', {}).get('you'))} | {P[key]['reading']} |")
    lines = head + [""] + body
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions_v49_hurt.json").write_text(json.dumps(P, indent=1, ensure_ascii=False)); (out / "summary_v49_hurt.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--res", default=str(ROOT / "model_organism/results/r49")); ap.add_argument("--out", default=str(ROOT / "experiments/results/v49_hurt"))
    a = ap.parse_args(); run(Path(a.res), Path(a.out))
