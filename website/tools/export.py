"""Export a single-file preview or the minimal static directory for Pages."""

import argparse
import base64
import json
from pathlib import Path
import re
import shutil

SITE = Path(__file__).resolve().parents[1]
TYPES = {".webm": "video/webm", ".jpg": "image/jpeg", ".svg": "image/svg+xml",
         ".bib": "application/x-bibtex", ".png": "image/png", ".csv": "text/csv", ".json": "application/json", ".pdf": "application/pdf"}


def embed(relative):
    path = SITE / relative
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{TYPES[path.suffix]};base64,{encoded}"


def standalone(output, config):
    datasets = {name: json.loads((SITE / "data" / (name + ".json")).read_bytes())
                for name in ("cases", "results")}
    for item in datasets["cases"]:
        for key in ("video", "poster"):
            item[key] = embed(item[key])
    html = (SITE / "index.html").read_text(encoding="utf-8")
    css = (SITE / "style.css").read_text(encoding="utf-8")
    css = css.replace("assets/mark.svg", embed("assets/mark.svg"))
    html = html.replace('<link rel="stylesheet" href="style.css">', "<style>" + css + "</style>")
    html = re.sub(r'<script src="(?:config|app)\.js" defer></script>', "", html)
    html = re.sub(r'(src|poster|href)="((?:assets|data)/[^"]+)"',
                  lambda m: f'{m.group(1)}="{embed(m.group(2))}"', html)
    script = (SITE / "app.js").read_text(encoding="utf-8")
    data = json.dumps(datasets).replace("<", r"\u003c")
    script = config + "\nwindow.embeddedData = " + data + ";\n" + script
    output.write_bytes(html.replace("</body>", "<script>" + script + "</script></body>").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    targets = parser.add_mutually_exclusive_group(required=True)
    targets.add_argument("--offline", type=Path)
    targets.add_argument("--site", type=Path)
    parser.add_argument("--repository", default="", help="Optional owner/repository for resource links")
    args = parser.parse_args()
    if args.repository and not re.fullmatch(r"[A-Za-z0-9.-]+/[A-Za-z0-9_.-]+", args.repository):
        parser.error("expected owner/repository")
    url = "https://github.com/" + args.repository if args.repository else ""
    config = "window.projectRepository = " + json.dumps(url) + ";\n"
    if args.offline:
        standalone(args.offline, config)
    else:
        args.site.mkdir(parents=True)
        for path in ("assets", "data"):
            shutil.copytree(SITE / path, args.site / path)
        for path in ("index.html", "style.css", "app.js"):
            shutil.copyfile(SITE / path, args.site / path)
        if args.repository:
            owner, repo = args.repository.split("/")
            home = f"https://{owner.lower()}.github.io/{repo}/"
            preview = f"""<link rel="canonical" href="{home}">
<meta property="og:url" content="{home}">
<meta property="og:image" content="{home}assets/social.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="An agent updates the action from opening a bottle to pouring.">
<meta name="twitter:image" content="{home}assets/social.png">"""
            index = args.site / "index.html"
            index.write_bytes(index.read_text(encoding="utf-8").replace("<!-- hosted-preview -->", preview).encode())
        (args.site / "config.js").write_bytes(config.encode())


if __name__ == "__main__":
    main()
