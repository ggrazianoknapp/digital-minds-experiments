"""Layout check of every view of docs/index.html at several widths: horizontal overflow, overlapping chart labels,
labels outside their card, empty charts. Writes qa/report.json and a full-page screenshot per view and width.
Run: uv run --with playwright python dashboard/qa_layout.py [view ...]   (uses the installed Google Chrome)"""
import asyncio, json, sys
from pathlib import Path
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs/index.html"
OUT = Path(sys.argv[0]).resolve().parent / "qa"; OUT.mkdir(exist_ok=True)
WIDTHS = [1440, 1024, 768, 390]

PROBE = r"""(view) => {
  const W = innerWidth, sec = document.getElementById("v-" + view), res = { view, W, overflow: document.documentElement.scrollWidth - W, wide: [], overlaps: [], outside: [], empty: [] };
  if (!sec) return res;
  const scroller = el => { for (let p = el.parentElement; p && p !== document.body; p = p.parentElement) { const o = getComputedStyle(p).overflowX; if (o === "auto" || o === "scroll" || o === "hidden") return true; } return false; };
  const name = el => el.tagName.toLowerCase() + (el.id ? "#" + el.id : "") + (el.classList.length ? "." + [...el.classList].slice(0, 2).join(".") : "");
  const vis = el => { const r = el.getBoundingClientRect(), cs = getComputedStyle(el); return r.width > 0 && r.height > 0 && cs.visibility !== "hidden" && cs.display !== "none" && +cs.opacity > 0.05; };
  for (const el of sec.querySelectorAll("*")) { const r = el.getBoundingClientRect();
    if (r.width > 0 && r.right > W + 2 && !scroller(el) && vis(el)) res.wide.push({ el: name(el), right: Math.round(r.right), text: (el.textContent || "").trim().slice(0, 60) }); }
  res.wide = res.wide.filter((x, i, a) => !a.some((y, j) => j !== i && x.text && y.text === x.text && y.right >= x.right && j < i)).slice(0, 8);
  for (const svg of sec.querySelectorAll("svg")) {
    if (!vis(svg) || scroller(svg)) continue;
    const ts = [...svg.querySelectorAll("text")].filter(t => vis(t) && (t.textContent || "").trim() && !/rotate/.test(t.getAttribute("transform") || "") && !/rotate/.test(t.parentElement.getAttribute("transform") || "")).map(t => ({ t, r: t.getBoundingClientRect(), s: t.textContent.trim().slice(0, 40) }));
    for (let i = 0; i < ts.length && res.overlaps.length < 12; i++) for (let j = i + 1; j < ts.length; j++) {
      const a = ts[i].r, b = ts[j].r, ix = Math.min(a.right, b.right) - Math.max(a.left, b.left), iy = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
      if (ix > 2 && iy > 2 && ix * iy > 0.25 * Math.min(a.width * a.height, b.width * b.height)) res.overlaps.push([ts[i].s, ts[j].s]); }
    const card = svg.closest(".card") || svg.parentElement, cr = card.getBoundingClientRect();
    for (const x of ts) if (x.r.left < cr.left - 2 || x.r.right > cr.right + 2) { res.outside.push({ text: x.s, card: name(card) }); if (res.outside.length > 8) break; }
  }
  for (const c of sec.querySelectorAll('[id$="-chart"], .chart')) if (vis(c) && c.getBoundingClientRect().height < 20) res.empty.push(name(c));
  return res;
}"""


async def main(views):
    async with async_playwright() as p:
        b = await p.chromium.launch(channel="chrome")
        if not views:
            pg = await b.new_page(); await pg.goto(f"file://{SRC}")
            views = await pg.evaluate("() => [...document.querySelectorAll('section.view')].map(s => s.id.slice(2))"); await pg.close()
        report = []
        for w in WIDTHS:
            pg = await b.new_page(viewport={"width": w, "height": 900}, reduced_motion="reduce")
            await pg.goto(f"file://{SRC}#overview"); await pg.wait_for_timeout(1500)
            for v in views:
                await pg.evaluate(f"location.hash = '{v}'"); await pg.wait_for_timeout(900)
                r = await pg.evaluate(PROBE, v); report.append(r)
                if w in (1440, 390):
                    await pg.screenshot(path=str(OUT / f"{v}_{w}.png"), full_page=True)
                bad = r["overflow"] > 0 or r["wide"] or r["overlaps"] or r["outside"] or r["empty"]
                print(f"{w:>4} {v:<20} overflow {r['overflow']:>4}  wide {len(r['wide'])}  overlaps {len(r['overlaps'])}  outside {len(r['outside'])}  empty {len(r['empty'])}{'  <<' if bad else ''}", flush=True)
            await pg.close()
        await b.close()
    (OUT / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))

asyncio.run(main(sys.argv[1:]))
