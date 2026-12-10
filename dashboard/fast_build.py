"""Rebuild docs/index.html from the template and the existing dashboard/data.json, without recompiling the data (for layout and text changes)."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
html = (ROOT / "dashboard/index.html").read_text().replace("/*__DATA__*/null", (ROOT / "dashboard/data.json").read_text())
for p in ("dashboard/dist/index.html", "docs/index.html"):
    (ROOT / p).write_text(html)
print("wrote docs/index.html", len(html))
