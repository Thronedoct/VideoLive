"""Render the paper byline and citation from CITATION.cff. Requires PyYAML only here."""

import argparse
from html import escape
from pathlib import Path

import yaml

from build_findings import replace_region

SITE = Path(__file__).resolve().parents[1]
ROOT = SITE.parent
CORRESPONDING_AUTHOR = "Lingbei Meng"


def render():
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_bytes())
    paper = cff["preferred-citation"]
    title, year = paper["title"], paper["year"]
    conference = paper["collection-title"]
    names = [f"{a['given-names']} {a['family-names']}" for a in paper["authors"]]
    institutions = list(dict.fromkeys(a["affiliation"] for a in paper["authors"]))
    indices = [institutions.index(a["affiliation"]) + 1 for a in paper["authors"]]
    if names.count(CORRESPONDING_AUTHOR) != 1:
        raise ValueError("The corresponding author must match exactly one paper author")
    authors = [
        f"{escape(n)}<sup>{i}{',✉' if n == CORRESPONDING_AUTHOR else ''}</sup>"
        for n, i in zip(names, indices)
    ]
    correspondence = "<sup>✉</sup> Corresponding author"
    affiliations = [f"<sup>{i}</sup> {escape(v)}" for i, v in enumerate(institutions, 1)]
    emails = " · ".join(f'<a href="mailto:{c["email"]}">{c["email"]}</a>' for c in cff["contact"])
    lines = [" and ".join(names[i:i + 3]) for i in range(0, len(names), 3)]
    bib = "\n".join([
        f"@inproceedings{{deng{year}videolive,",
        "  title     = {" + title.replace("VideoLive", "{VideoLive}") + "},",
        "  author    = {" + " and\n               ".join(lines) + "},",
        f"  booktitle = {{{conference}}},",
        f"  year      = {{{year}}},",
        f"  url       = {{{paper['url']}}}",
        "}",
    ])
    yield SITE / "data/videolive.bib", bib + "\n"
    readme = ROOT / "README.md"
    md = replace_region(readme.read_text(encoding="utf-8"), "paper", [
        f'<h1 align="center">{escape(title)}</h1>',
        f'<p align="center"><strong>Accepted at ICLR {year}</strong></p>',
        '<p align="center">' + ", ".join(a.replace(" ", "&nbsp;") for a in authors) + "</p>",
        '<p align="center">' + "<br>".join([*affiliations, correspondence]) + "</p>",
    ])
    md = replace_region(md, "bibtex", ["", "```bibtex", bib, "```", ""])
    yield readme, replace_region(md, "contact", [emails])

    index = SITE / "index.html"
    page = replace_region(index.read_text(encoding="utf-8"), "paper-meta", [
        f"<title>{escape(title)} · ICLR {year}</title>",
        f'<meta name="citation_title" content="{escape(title)}">',
        *(f'<meta name="citation_author" content="{escape(n)}">' for n in names),
        f'<meta name="citation_conference_title" content="{escape(conference)}">',
        f'<meta name="citation_publication_date" content="{year}">',
        f'<meta name="citation_abstract_html_url" content="{paper["url"]}">',
        f'<meta property="og:title" content="{escape(title)} · ICLR {year}">',
    ])
    label, subtitle = title.split(": ", 1)
    page = replace_region(page, "byline", [
        f'<p class="venue">Accepted at ICLR {year}</p>',
        f'<h1><span>{escape(label)}:</span> {escape(subtitle)}</h1>',
        '<p class="authors">' + " ".join(f'<span>{a}</span>' for a in authors) + '</p>',
        '<p class="institutions">' + " ".join(f'<span>{a}</span>' for a in affiliations) + '</p>',
        f'<p class="correspondence">{correspondence}</p>',
    ])
    page = replace_region(page, "bibtex", [f'<pre><code id="bibtex">{escape(bib)}</code></pre>'])
    yield index, replace_region(page, "contact", [emails])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if any generated output differs")
    args = parser.parse_args()
    for path, content in render():
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            if args.check:
                parser.error(f"{path.name} is out of date. Run python website/tools/sync_paper.py")
            path.write_bytes(content.encode("utf-8"))


if __name__ == "__main__":
    main()
