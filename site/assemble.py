"""Assemble docs/index.html : charte commune (CSS de la page grippe) + CSS, corps et script propres."""
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHARTE = ROOT.parent / "grippe-france-prevision" / "docs"
DOCS = ROOT / "docs"

base = (CHARTE / "index.html").read_text(encoding="utf-8")
base_css = re.search(r"<style>\n(.*?)</style>", base, re.S).group(1)
for sub in ["fonts", "vendor"]:
    shutil.copytree(CHARTE / sub, DOCS / sub, dirs_exist_ok=True)

head = """<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Radios thoraciques et COVID-19 · Maxime Vigier</title>
<meta name="description" content="Classification de radiographies thoraciques en 4 classes : benchmark de 36 configurations, du machine learning classique au transfer learning, et analyse du biais de source.">
<link rel="preload" href="fonts/geist.woff2" as="font" type="font/woff2" crossorigin>
<link rel="preload" href="fonts/fraunces.woff2" as="font" type="font/woff2" crossorigin>
"""
html = (head + "<style>\n" + base_css + (ROOT / "site/page.css").read_text(encoding="utf-8") + "</style>\n</head>\n<body>\n"
        + (ROOT / "site/page_body.html").read_text(encoding="utf-8")
        + '\n<script src="vendor/d3.min.js"></script>\n<script src="data.js"></script>\n<script>\n'
        + (ROOT / "site/page.js").read_text(encoding="utf-8") + "</script>\n</body>\n</html>\n")
(DOCS / "index.html").write_text(html, encoding="utf-8")
(DOCS / ".nojekyll").touch()
print("index.html", len(html) // 1024, "Ko")
