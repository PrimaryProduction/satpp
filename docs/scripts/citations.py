"""Turn the author-year citations of the documentation into Quarto citations.

The keys come from ``references.bib``. A narrative citation keeps its author text
and links the year, ``Morel & Berthon (1989)`` -> ``Morel & Berthon [-@morel1989]``.
A parenthetical one becomes a citation group, ``(Lee et al. 2002, 2007)`` ->
``[@lee2002; @lee2007]``. A bare ``Kulk et al. 2020`` outside parentheses is
treated as narrative. A single name with a year and no parentheses (``Arrigo
1998``) is a model name and is left alone, as are headings, links, code and maths.

``model_notes.py`` passes its notes through `cite`. Run this script once to
convert the notebooks and pages in place, and to list the citations that have no
key::

    uv run python docs/scripts/citations.py [--dry]
"""

import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIB = ROOT / "references.bib"

NAME = r"[A-ZÀ-Ý][A-Za-zÀ-ÿ'’\-]+"
LATER = rf"(?:(?:van|de|von|del|da) )?{NAME}|…"
AUTH = (rf"{NAME}(?:, (?:{LATER}))*(?:,? (?:&|and) (?:{LATER}))?"
        r"(?: et al\.?)?")
YEAR = r"(?:19|20)\d\d[a-z]?"
YEARS = rf"{YEAR}(?:, {YEAR})*"
PROTECT = re.compile(
    r"^(?:```|~~~).*?^(?:```|~~~)[^\n]*$"  # fenced code and diagrams
    r"|\$\$.*?\$\$"                         # display maths
    r"|(?<!\\)\$[^$\n]+\$"                  # inline maths
    r"|`[^`\n]+`"                           # inline code
    r"|!?\[[^\]\n]*\]\([^)\n]*\)"           # links and images
    r"|\[[^\]\n]*@[^\]\n]*\]|-?@[\w:.\-]+"  # existing citations
    r"|^#{1,6} [^\n]*$|^:::[^\n]*$"         # headings and divs
    r"|<[^>\n]+>|https?://\S+",             # HTML and URLs
    re.M | re.S)


def norm(name):
    """Return a surname as lower-case ASCII without spaces or punctuation.

    Parameters
    ----------
    name : str
        Surname.

    Returns
    -------
    str
        Normalised name.
    """
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", s.lower())


def load_keys(path=BIB):
    """Read the citation keys and their authors from the bibliography.

    Parameters
    ----------
    path : Path, optional
        BibTeX file. Default ``references.bib``.

    Returns
    -------
    dict
        ``(first author, year) -> [(key, letter, authors)]``, with the first
        author and year taken from the key (``lee2005``, ``arrigo1998b``) and
        ``authors`` the normalised surnames of all authors.
    """
    table = {}
    text = path.read_text()
    for m in re.finditer(r"@\w+\{([a-z]+)(\d{4})([a-z]?),(.*?)\n\}", text, re.S):
        name, year, letter, body = m.groups()
        a = re.search(r"author = \{(.*)\}", body)
        names = a.group(1).split(" and ") if a else []
        authors = [norm(p.split(",")[0]) for p in names]
        table.setdefault((name, year), []).append((name + year + letter, letter,
                                                    authors))
    return table


KEYS = load_keys() if BIB.exists() else {}


def resolve(auth, year):
    """Return the key of one author-year citation, or None.

    Parameters
    ----------
    auth : str
        Author text, e.g. ``"Morel & Berthon"`` or ``"Lee et al."``.
    year : str
        Year with an optional letter, e.g. ``"1998b"``.

    Returns
    -------
    str or None
        The key, or None when no entry, or more than one, fits.
    """
    etal = "et al" in auth
    names = [n for n in re.split(r",? (?:&|and) |, ", auth.replace(" et al.", "")
                                 .replace(" et al", "")) if n and n != "…"]
    first = norm(names[0])
    cands = KEYS.get((first, year[:4]), [])
    if year[4:]:
        cands = [c for c in cands if c[1] == year[4:]] or cands[:0]
        return cands[0][0] if len(cands) == 1 else None
    if len(cands) > 1 and len(names) > 1:
        cands = [c for c in cands if norm(names[1]) in c[2][1:2]] or cands
    if len(cands) > 1 and etal:
        cands = [c for c in cands if len(c[2]) >= 3] or cands
    if len(cands) > 1 and not etal and len(names) == 2:
        cands = [c for c in cands if len(c[2]) == 2] or cands
    if len(cands) > 1:
        cands = [c for c in cands if not c[1]] or cands
    return cands[0][0] if len(cands) == 1 else None


def keys_for(auth, years):
    """Return the keys of an author text with one or more years, or None.

    Parameters
    ----------
    auth : str
        Author text.
    years : str
        Comma-separated years, e.g. ``"2002, 2007"``.

    Returns
    -------
    list of str or None
        One key per year, or None if any year has no key.
    """
    keys = [resolve(auth, y) for y in years.split(", ")]
    return None if None in keys else keys


def split_author(auth, years):
    """Find the citation in an author text that may start with other words.

    ``"PSM, Morel"`` with 1991 gives ``("PSM, ", "Morel", keys)``.

    Parameters
    ----------
    auth : str
        Text matched as authors.
    years : str
        Comma-separated years.

    Returns
    -------
    tuple or None
        ``(leading text, author text, keys)``, or None.
    """
    lead = ""
    while auth:
        keys = keys_for(auth, years)
        if keys:
            return lead, auth, keys
        m = re.match(r"[^,&]+?(?:, |,? (?:&|and) )", auth)
        if not m:
            return None
        lead, auth = lead + m.group(0), auth[m.end():]
    return None


def group(content, missing):
    """Convert the inside of a parenthesis made only of citations.

    Parameters
    ----------
    content : str
        Text between the parentheses.
    missing : set
        Collects author-year citations that have no key.

    Returns
    -------
    str or None
        The citation group ``[@a; @b]``, or None to leave the text alone.
    """
    items = []
    part_re = re.compile(rf"(?P<pre>(?:e\.g\.|see|cf\.) )?(?P<auth>{AUTH}),? "
                         rf"(?P<years>{YEARS})(?P<loc>, [^;]+)?")
    for part in content.split("; "):
        found = None
        # Try the whole part, then with leading words ("Eq. 4, ") as a prefix.
        starts = [0] + [m.end() for m in re.finditer(r", ", part)]
        for s in starts:
            m = part_re.fullmatch(part[s:])
            if not m:
                continue
            hit = split_author(m["auth"], m["years"])
            if hit and not hit[0] and not re.search(rf"\b{YEAR}\b", part[:s]):
                pre = (part[:s] + (m["pre"] or "")).strip()
                found = (pre, hit[2], (m["loc"] or "")[2:])
                break
            missing.add(f"{m['auth']} {m['years']}")
        if not found:
            return None
        pre, keys, loc = found
        if re.search(rf"\b{YEAR}\b", loc):
            return None  # another citation in the locator
        cites = [f"@{k}" for k in keys]
        cites[0] = (pre + " " if pre else "") + cites[0]
        if loc:
            cites[-1] += f", {loc}"
        items.extend(cites)
    return "[" + "; ".join(items) + "]"


def convert_plain(text, missing):
    """Convert the citations in text that holds no code, maths or links.

    Parameters
    ----------
    text : str
        Markdown text.
    missing : set
        Collects author-year citations that have no key.

    Returns
    -------
    str
        Text with Quarto citations.
    """
    def paren(m):
        return group(m.group(1), missing) or m.group(0)

    text = re.sub(r"\(([^()\n]*\d{4}[a-z]?[^()\n]*)\)", paren, text)

    def narrative(m):
        hit = split_author(m["auth"], m["years"])
        if not hit:
            missing.add(f"{m['auth']} {m['years']}")
            return m.group(0)
        lead, auth, keys = hit
        if m["loc"] and re.search(rf"\b{YEAR}\b|;", m["loc"]):
            return m.group(0)
        cites = "; ".join(f"-@{k}" for k in keys)
        loc = f", {m['loc']}" if m["loc"] else ""
        return f"{lead}{auth} [{cites}{loc}]"

    text = re.sub(rf"(?P<auth>{AUTH}) \((?P<years>{YEARS})(?:, (?P<loc>[^()\n]+))?\)",
                  narrative, text)

    def bare(m):
        if not re.search(r"et al|&| and ", m["auth"]):
            return m.group(0)
        before = text[:m.start()]
        if before.count("(") > before.count(")") or before.endswith("["):
            return m.group(0)  # inside a parenthesis that is not a citation
        return narrative(m)

    return re.sub(rf"(?P<auth>{AUTH}) (?P<years>{YEARS})(?P<loc>)(?![\d\]])", bare,
                  text)


def cite(text, missing=None):
    """Convert the author-year citations of a Markdown text.

    Parameters
    ----------
    text : str
        Markdown.
    missing : set, optional
        Collects author-year citations that have no key.

    Returns
    -------
    str
        Markdown with Quarto citations.
    """
    missing = set() if missing is None else missing
    out, pos = [], 0
    for m in PROTECT.finditer(text):
        out.append(convert_plain(text[pos:m.start()], missing))
        out.append(m.group(0))
        pos = m.end()
    out.append(convert_plain(text[pos:], missing))
    return "".join(out)


def to_source(text):
    """Split notebook cell text into the list-of-lines form.

    Parameters
    ----------
    text : str
        Cell text.

    Returns
    -------
    list of str
        Lines with their newlines.
    """
    lines = text.split("\n")
    return [ln + "\n" for ln in lines[:-1]] + ([lines[-1]] if lines[-1] else [])


def save_notebook(path, nb, raw):
    """Write a notebook in the JSON layout it was read in.

    Parameters
    ----------
    path : Path
        Notebook file.
    nb : dict
        Notebook.
    raw : str
        Original file text, used to detect indentation, escaping and the final
        newline.
    """
    layout = next((i, e, end) for i in (1, 2) for e in (False, True)
                  for end in ("\n", "")
                  if json.dumps(json.loads(raw), indent=i, ensure_ascii=e) + end == raw)
    path.write_text(json.dumps(nb, indent=layout[0], ensure_ascii=layout[1])
                    + layout[2])


def pages():
    """Return the notebooks and Quarto pages of the site.

    Returns
    -------
    list of Path
        Pages, without the generated API and notes pages.
    """
    skip = ("_site", ".jupyter", ".ipynb_checkpoints", "docs/code/",
            "docs/models/notes.qmd", "docs/references.qmd")
    found = sorted(ROOT.glob("*.ipynb")) + sorted(ROOT.glob("*.qmd"))
    for d in ("docs", "model_notebooks"):
        found += sorted((ROOT / d).rglob("*.ipynb")) + sorted((ROOT / d).rglob("*.qmd"))
    return [p for p in found
            if not any(s in p.relative_to(ROOT).as_posix() for s in skip)]


def main():
    """Convert every page in place and print the citations without a key."""
    dry = "--dry" in sys.argv
    missing = set()
    for path in pages():
        raw = path.read_text()
        if path.suffix == ".qmd":
            new = cite(raw, missing)
            if new != raw and not dry:
                path.write_text(new)
            changed = new != raw
        else:
            nb = json.loads(raw)
            changed = False
            for c in nb["cells"]:
                tags = c["metadata"].get("tags", [])
                if c["cell_type"] != "markdown" or "notes" in tags:
                    continue
                old = "".join(c["source"])
                new = cite(old, missing)
                if new != old:
                    c["source"] = to_source(new)
                    changed = True
            if changed and not dry:
                save_notebook(path, nb, raw)
        if changed:
            print("converted", path.relative_to(ROOT))
    print("\nNo key:", "; ".join(sorted(missing)) or "none")


if __name__ == "__main__":
    main()
