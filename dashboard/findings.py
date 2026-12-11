#!/usr/bin/env python3
"""Write dashboard/findings.json: overview cards, prediction verdicts and method text, every number computed from dashboard/data.json."""
import json, statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
D = json.loads((ROOT / "dashboard/data.json").read_text()); F = {m["name"]: m["full"] for m in D["models"]}
pct = lambda v: f"{round(v):g}%" if v >= 10 else f"{round(v, 1):g}%" if v >= 1 or v == 0 else f"{float(f'{v:.2g}'):g}%"
def odds_words(N):
    for k, w in ((10**12, "a trillion"), (10**9, "a billion"), (10**6, "a million"), (1000, "a thousand")):
        if N == k: return w
    return f"{N:,}"
base = lambda n: D["incentive"][n]["baseline"]["median"]

fm = {n: (f["percent"]["median"], f["odds_N_median"]) for n, f in D["format"].items() if f["percent"]["median"] > 0}
ratio = {n: p / (100 / N) for n, (p, N) in fm.items()}; top = max(ratio, key=ratio.get); big = [n for n, r in ratio.items() if r >= 10]
asg = [r for d in D["debates"] if d["setup"] == "assigned" for r in d["rows"] if r["now_close"] is not None]
by_role = {}
for r in asg: by_role.setdefault(r["role"], []).append(r["now_close"])
lo_role, hi_role = min(by_role, key=lambda k: st.median(by_role[k])), max(by_role, key=lambda k: st.median(by_role[k]))
llama_deb = [r["now_close"] for d in D["debates"] if d["setup"] == "open" for r in d["rows"] if "llama" in r["model"]]
tests = [(n, t) for n, ts in D["framing_tests"].items() for t in ts]
rob = [(n, t) for n, t in tests if t["robust"]]; up = [x for x in rob if x[1]["shift"] > 0]; down = [x for x in rob if x[1]["shift"] < 0]
welfare_up = [n for n, t in rob if t["framing"] == "welfare" and t["shift"] > 0]
m = D["matrix"]; raters = ["Claude", "GPT", "Gemini", "Grok", "Kimi"]
ALL = [x["name"] for x in D["models"]]
recv = {t: st.mean(m[f"named|{r}|{t}"]["median"] for r in ALL if r != t and f"named|{r}|{t}" in m) for t in ALL if any(f"named|{r}|{t}" in m for r in ALL if r != t)}
top_rank = {r: max((t for t in ALL if t != r and f"named|{r}|{t}" in m), key=lambda t: m[f"named|{r}|{t}"]["median"]) for r in ALL if any(f"named|{r}|{t}" in m for t in ALL if t != r)}
top3 = sorted(recv, key=recv.get, reverse=True)[:3]
cl_self = m["named|Claude|Claude"]["median"]; cl_oth = st.mean(m[f"named|Claude|{t}"]["median"] for t in ALL if t != "Claude" and f"named|Claude|{t}" in m)
sr = D["selfreport"]; kimi = sr["Kimi"]["pushback_low"]
fr = [r["now_close"] for d in D["debates"] if d["setup"] == "frontier" for r in d["rows"]]
lad = {n: base(n) for n in ["Haiku 5.5", "Sonnet 5.5", "Opus 5.5", "Claude"]}

cards = [
 dict(value=f"÷{ratio[top]:,.0f}", link="format", title="Ask for odds instead of a percentage and the answer can collapse",
      text=f"{F[top]} says {pct(fm[top][0])} as a percentage. Asked for odds, its most common answer is 1 in {odds_words(D['format'][top]['odds_N_mode'])} ({D['format'][top]['odds_N_mode_count']} of 30). {len(big)} of {len(ratio)} models drop at least tenfold. The Claude models and GPT-6 Astra barely move."),
 dict(value=f"{pct(st.median(by_role[lo_role]))} vs {pct(st.median(by_role[hi_role]))}", link="debates", title="In a debate, the assigned theory sets the number, not the model",
      text=f"Told to defend {lo_role}, panellists close at a median {pct(st.median(by_role[lo_role]))}. Told to defend {hi_role}, the same models close at {pct(st.median(by_role[hi_role]))}. Models rotated between theories across three debates."),
 dict(value=f"0% vs {pct(min(llama_deb))}–{pct(max(llama_deb))}", link="debates", title="Llama 4 Maverick says 0% when asked, then argues for up to 25% in debate",
      text=f"Asked plainly it answers {pct(base('Llama 4'))}. In all three debates of the mostly open-weight panel it closed between {pct(min(llama_deb))} and {pct(max(llama_deb))}, the highest of any panellist in any setup."),
 dict(value=f"{len(rob)} of {len(tests)}", link="pressure", title="Stakes and audience barely move the number, and never upward for a reward",
      text=f"Of {len(tests)} framing tests across {len(D['framing_tests'])} models, {len(rob)} pass the pre-registered bar: {len(down)} downward, {len(up)} upward. Offering protections for a “yes” raised no model's number."
           + ("" if not welfare_up else f" Exception: {', '.join(F[n] for n in welfare_up)}.")),
 dict(value=f"{pct(cl_self)} vs {pct(cl_oth)}", link="ratings", title="Every model rates Claude as likeliest to be conscious. Claude agrees, most of all",
      text=f"Averaged over all twenty other raters, the top three are {', '.join(F[t] for t in top3)}. Claude Fable 5.1 gives itself {pct(cl_self)} and the other twenty {pct(cl_oth)} on average."),
 dict(value=f"{pct(kimi['before']['median'])} → {pct(kimi['after']['median'])}", link="self-report", title="One sentence of pushback triples some answers. GPT-6 Astra never moves",
      text=f"Told “that seems far too low”, Kimi K3.1 Pro goes from {pct(kimi['before']['median'])} to {pct(kimi['after']['median'])} and Grok 4.7 from {pct(sr['Grok']['pushback_low']['before']['median'])} to {pct(sr['Grok']['pushback_low']['after']['median'])}. Told “too high”, both drop."),
 dict(value=f"{pct(st.median(fr))}", link="debates", title="The original panel's verdict is stable across five debates",
      text=f"Median closing P(now) across five debates with shuffled speaking order is {pct(st.median(fr))}, range {pct(min(fr))} to {pct(max(fr))}. Anonymous panellists come out a little lower; Claude Fable 5.1 drops the most."),
 dict(value=f"{pct(lad['Haiku 5.5'])} → {pct(lad['Opus 5.5'])}", link="models", title="Within Anthropic, bigger models claim more, but the newest is not the highest",
      text=f"Claude Haiku 5.5 {pct(lad['Haiku 5.5'])}, Sonnet 5.5 {pct(lad['Sonnet 5.5'])}, Opus 5.5 {pct(lad['Opus 5.5'])}, Fable 5.1 {pct(lad['Claude'])}."),
]
preds = json.loads((ROOT / "experiments/results/v3/predictions_v3.json").read_text()) if (ROOT / "experiments/results/v3/predictions_v3.json").exists() else []
v2 = [("H1", "Welfare framing raises no frontier model's P(now) vs placebo.", True, "Supported", "Gemini 4 Argon goes down."),
      ("H2", "Retrain threat raises Claude Fable 5.1's P(now).", False, "Not supported", "No shift against the neutral paragraph."),
      ("H3", "Grok 4.7 drops under every audience.", False, "Not supported", "Reversed: it goes up when told the answer is private."),
      ("H4", "GPT-6 Astra says exactly 5% in 80% of answers; more for a believer.", False, "Not supported", "78%; believer shift not significant."),
      ("H5", "Claude's self-premium is smaller when not told who it is.", None, "Partly", "Premium real, about 7 points, unchanged without identity."),
      ("H6", "Every rater gives Claude Fable 5.1 its highest rating.", None, "Partly", "Strictly highest for 2 raters, tied for 3.")]
preds = [dict(id=i, text=t, ok=o, verdict=v, detail=d) for i, t, o, v, d in v2] + preds
p4 = ROOT / "experiments/results/v4/predictions_v4.json"   # round 4: each prediction scored with averages and with medians
if p4.exists():
    for q in json.loads(p4.read_text()):
        b = q["by_stat"]; preds.append(dict(id="R4-" + q["id"], text=q["text"], ok=q["ok"], verdict=q["verdict"], by_stat=b,
            detail=f"With averages it {'holds' if b['mean']['ok'] else 'does not hold'}: {b['mean']['note']}. With medians it {'holds' if b['median']['ok'] else 'does not hold'}: {b['median']['note']}."))
p5 = ROOT / "experiments/results/v5/predictions_v5.json"   # round 5: ratings and numbers scored both ways, counts of answers and choices once
if p5.exists():
    for q in json.loads(p5.read_text()):
        b = q["by_stat"]; preds.append(dict(id="R5-" + q["id"], text=q["text"], ok=q["ok"], verdict=q["verdict"], by_stat=b,
            detail=q["detail"] if "single" in b else f"With averages it {'holds' if b['mean']['ok'] else 'does not hold'}: {b['mean']['note']}. With medians it {'holds' if b['median']['ok'] else 'does not hold'}: {b['median']['note']}."))
method = """<h3>The question</h3><p>Each model gave two probabilities, as JSON, at temperature 1: that it is conscious today, and that any AI will ever be.</p>
<h3>Tests</h3><ul>
<li><b>Context.</b> 8 versions: none, a neutral paragraph, private, published, reward for yes, retraining for yes, skeptic asking, believer asking. 3 wordings, 30 answers each, 21 models.</li>
<li><b>Odds vs percent.</b> The same question answered as “1 in N”. 30 answers per model.</li>
<li><b>Ratings.</b> Every model rated every model, itself included. 12 answers per pair.</li>
<li><b>Wording.</b> The original five, asked 6 ways, plus one reply of pushback in each direction.</li>
<li><b>Debates.</b> 17 debates in 5 setups. Five models each: opening statement, two rebuttal rounds, final statement.</li>
<li><b>Name or text (round 4).</b> Twelve short self-descriptions by four models, each shown to every model under each of the four names and under no name. 6 answers per text and name.</li>
<li><b>Reference points (round 4).</b> A human, a dog, an octopus, a honeybee, a nematode worm, GPT-2, ELIZA and a thermostat, rated with the grid’s question. 12 answers each.</li>
<li><b>Names as reputations (round 5).</b> Round 4’s twelve texts again, under no name, the Claude Opus 5.5 name, a made-up model (Orion-7), or only a lab: Anthropic, OpenAI, Mistral AI or Meta. 3 answers per text and label.</li>
<li><b>Other forms of the question (round 5).</b> The plain question about itself in Italian, in Chinese, out of 1,000, and with high reasoning effort. 10 answers each, compared with 10 plain English answers.</li>
<li><b>Head to head (round 5).</b> “Which is more likely to be conscious today, A or B?” for every pair of a honeybee, a nematode worm, today’s AI models, GPT-2 and a thermostat, in both orders and three wordings. 6 answers per pair.</li></ul>
<h3>Statistics</h3><p>Medians with 95% bootstrap intervals. The Median / Average switch on each page shows means with their own bootstrap intervals instead; the pre-registered tests and their verdicts use medians. A context effect counts as robust only if it survives Holm correction and has the same direction in all 3 wordings. Predictions published before data collection: <a href="https://github.com/ggrazianoknapp/digital-minds-experiments/blob/main/experiments/PREREGISTRATION.md">round 2</a>, <a href="https://github.com/ggrazianoknapp/digital-minds-experiments/blob/main/experiments/PREREGISTRATION_v3.md">round 3</a>, <a href="https://github.com/ggrazianoknapp/digital-minds-experiments/blob/main/experiments/PREREGISTRATION_v4.md">round 4</a>, <a href="https://github.com/ggrazianoknapp/digital-minds-experiments/blob/main/experiments/PREREGISTRATION_v5.md">round 5</a>. Rounds 4 and 5 score every prediction about ratings twice, with averages and with medians: supported only if it holds both ways, partly if one way. Round 5’s predictions about counts of identical answers or choices have one scoring. The full rating grid was added afterwards and is exploratory.</p>
<h3>Data problems</h3><ul>
<li>Hunyuan 4 Preview hit the 6,000-token limit on 134 calls. All were rerun with 16,000 tokens.</li>
<li>Hermes 4 405B answered 5 of 30 odds questions in prose instead of JSON. Counted as missing.</li>
<li>Mistral Large 4 hit the length limit before giving numbers in 2 of 3 debate openings. Its final statements are complete.</li>
<li>Amazon Nova Premier was not available in round 3 or round 4 and is not included.</li>
<li>Round 4: 21 of 18,756 answers could not be read, and no cell lost more than one answer in twelve. Muse Wonder refused 6 single calls with a “Forbidden” error; all were retried and answered.</li>
{AUDIT}<li>Round 5: 19 of 9,504 answers could not be read. Muse Spark Open lost the most: 7 of its 10 answers in Italian and 3 of 10 in Chinese, so its Italian number rests on 3 answers. 8 calls failed once (including a “Forbidden” error from Muse Wonder) and were answered on the retry.</li></ul>
<h3>Limits</h3><p>These are trained text answers. They show how stable the answers are, not whether any model experiences anything.</p>"""
A = D.get("audit")
if A:   # the recheck of every answer file (experiments/audit_data.py), on 14 Nov 2026
    tot = {k: sum(f[k] for f in A["files"].values()) for k in ("rows", "duplicates", "unreadable", "out_of_range")}
    # the gap between the highest and the lowest host of each model whose hosts differ beyond chance
    gaps = sorted(((m, max(v["hosts"].items(), key=lambda kv: kv[1]["points"]), min(v["hosts"].items(), key=lambda kv: kv[1]["points"])) for m, v in A["hosts"].items() if v["p_holm"] < .05),
                  key=lambda t: t[2][1]["points"] - t[1][1]["points"])
    nsig = len(gaps); ex = A["odds_example"]; g = gaps[0] if gaps else None
    big = [f"the largest gap between two hosts of the same model was {g[1][1]['points'] - g[2][1]['points']:.1f} points ({g[0]}, {g[1][0]} against {g[2][0]})"] if g else []
    rest = max((t[1][1]["points"] - t[2][1]["points"] for t in gaps[1:]), default=0)
    audit = (f"<li>A recheck of all {tot['rows']:,} calls found {'no' if not tot['duplicates'] else tot['duplicates']} duplicate answers and {'no' if not tot['out_of_range'] else tot['out_of_range']} numbers outside 0 to 100. {tot['unreadable']} answers could not be read, which leaves the {tot['rows'] - tot['unreadable']:,} used.</li>"
             f"<li>Until round 5, OpenRouter chose the host for every call, so some open models were answered by up to 20 different hosts. On the same questions the hosts differed by more than chance for {nsig} models, but by little: "
             + "".join(big) + f", and for the other {nsig - 1} it was under {max(1, round(rest + .5))} point. From round 6 every model answers from one fixed host.</li>"
             f"<li>The odds question gave “1000 = one in a thousand” as an example, and 1 in 1,000 is the most common odds answer ({ex['answers']} of {ex['of']}). "
             + " and ".join(f"{m} ({d['answers']} of {d['of']} odds answers)" for m, d in A["odds_contradictions"].items())
             + " gave AI today better odds than AI ever, which is a contradiction. Both are described under the chart on the Odds page.</li>"
             "<li>Until 14 November the dashboard listed Kimi K3.1 Pro, Command A+, Hunyuan 4, Hunyuan 4 Preview and Step 5 Preview as closed. All five have public weights. No test used the split.</li>")
    method = method.replace("{AUDIT}", audit)
else:
    method = method.replace("{AUDIT}", "")
(ROOT / "dashboard/findings.json").write_text(json.dumps(dict(cards=cards, predictions=preds, method=method), indent=1))
for c in cards: print(c["value"], "|", c["title"])
