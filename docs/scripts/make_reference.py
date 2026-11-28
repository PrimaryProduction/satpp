"""Write the API reference pages of the documentation from the numpydoc docstrings.

One page per subpackage (and one for the top-level modules) is written to
``docs/reference``. Run from the repository root::

    uv run python docs/scripts/make_reference.py
"""
import importlib
import inspect
import pkgutil
import re
from pathlib import Path

import satpp

OUT = Path(__file__).resolve().parents[1] / "reference"
SECTIONS = ("Parameters", "Returns", "Yields", "Raises", "Attributes", "See Also",
            "Notes", "References", "Examples")
PAGES = {
    "core": ("Package, configuration and units",
             ["satpp", "satpp.config", "satpp.units",
              "satpp.figure_settings"]),
    "astronomy": ("astronomy", None),
    "light": ("light", None),
    "optics": ("optics", None),
    "chlorophyll": ("chlorophyll", None),
    "physiology": ("physiology", None),
    "models": ("models", None),
    "hybrid": ("hybrid", ["satpp.hybrid"]),
    "diagnostics": ("diagnostics", None),
}


def split_sections(doc):
    """Split a numpydoc docstring into its free text and its named sections.

    Parameters
    ----------
    doc : str
        Cleaned docstring.

    Returns
    -------
    text : str
        Summary and extended description.
    sections : dict
        Section name to its body.
    """
    lines = doc.split("\n")
    text, sections, cur = [], {}, None
    i = 0
    while i < len(lines):
        if (lines[i].strip() in SECTIONS and i + 1 < len(lines)
                and re.fullmatch(r"-{3,}", lines[i + 1].strip())):
            cur = lines[i].strip()
            sections[cur] = []
            i += 2
            continue
        (sections[cur] if cur else text).append(lines[i])
        i += 1
    sections = {k: "\n".join(v).rstrip() for k, v in sections.items()}
    return "\n".join(text).strip(), sections


def esc(s):
    """Escape the Markdown characters that docstring text uses literally.

    Parameters
    ----------
    s : str
        Text.

    Returns
    -------
    str
        Escaped text.
    """
    lead = s[:2] if s.startswith(("* ", "- ")) else ""
    s = s[len(lead):]
    for ch in "\\[]*":
        s = s.replace(ch, "\\" + ch)
    return lead + s


def params_md(body):
    """Render a Parameters or Returns section as a definition list.

    Parameters
    ----------
    body : str
        Section body.

    Returns
    -------
    str
        Markdown.
    """
    out, desc = [], []

    def flush():
        if desc:
            out.append(":   " + esc(" ".join(d.strip() for d in desc)) + "\n")
            desc.clear()

    for line in body.split("\n"):
        if line and not line.startswith(" "):
            flush()
            name, _, typ = line.partition(" : ")
            out.append(f"`{name.strip()}`" + (f" : *{typ.strip()}*" if typ else ""))
        elif line.strip():
            desc.append(line)
    flush()
    return "\n".join(out)


def text_md(text):
    """Render free text, keeping indented equation blocks as code.

    Parameters
    ----------
    text : str
        Text from a docstring.

    Returns
    -------
    str
        Markdown.
    """
    blocks, para, code = [], [], []
    for line in text.split("\n") + [""]:
        if line.startswith("    ") or (code and line.startswith("  ") and line.strip()):
            if para:
                blocks.append(" ".join(para))
                para = []
            code.append(line)
        else:
            if code:
                blocks.append("```text\n" + "\n".join(code) + "\n```")
                code = []
            if line.strip():
                bullet = line.lstrip().startswith(("* ", "- "))
                para.append(("\n" if bullet else "") + esc(line.strip()))
            elif para:
                blocks.append(" ".join(para).strip())
                para = []
    return "\n\n".join(blocks)


def doc_md(doc):
    """Render a whole numpydoc docstring.

    Parameters
    ----------
    doc : str
        Docstring.

    Returns
    -------
    str
        Markdown.
    """
    text, sections = split_sections(inspect.cleandoc(doc or ""))
    out = [text_md(text)]
    for name, body in sections.items():
        out.append(f"**{name}**\n")
        if name in ("Parameters", "Returns", "Yields", "Raises", "Attributes"):
            out.append(params_md(body))
        else:
            out.append(text_md(body))
    return "\n\n".join(out)


def module_md(name):
    """Markdown for one module: its docstring and every public function and class.

    Parameters
    ----------
    name : str
        Module name.

    Returns
    -------
    str
        Markdown.
    """
    mod = importlib.import_module(name)
    out = [f"## `{name}` {{#{name}}}\n",
           "```text\n" + inspect.cleandoc(mod.__doc__ or "") + "\n```"]
    for obj_name, obj in vars(mod).items():
        if obj_name.startswith("_") or getattr(obj, "__module__", None) != name:
            continue
        if inspect.isfunction(obj) or inspect.isclass(obj):
            try:
                sig = str(inspect.signature(obj))
            except (TypeError, ValueError):
                sig = "(...)"
            sig = re.sub(r"array\(\[[^\]]*\]\)", "array([...])", sig.replace("\n", " "))
            sig = re.sub(r"\s+", " ", sig)
            kind = "class" if inspect.isclass(obj) else "def"
            out.append(f"### `{obj_name}` {{#{name}.{obj_name}}}\n\n"
                       f"```python\n{kind} {obj_name}{sig}\n```\n\n"
                       + doc_md(obj.__doc__))
    return "\n\n".join(out)


def main():
    """Write the reference pages and their index."""
    OUT.mkdir(parents=True, exist_ok=True)
    all_mods = [m.name for m in pkgutil.walk_packages(satpp.__path__,
                                                      "satpp.")]
    index = ["---", 'title: "Reference"', "---", "",
             "Every module and public function in `satpp`, generated from the "
             "numpydoc docstrings by `docs/scripts/make_reference.py`.", "",
             "| Page | Modules |", "|---|---|"]
    for key, (title, mods) in PAGES.items():
        if mods is None:
            mods = [f"satpp.{key}"] + sorted(
                m for m in all_mods if m.startswith(f"satpp.{key}."))
        body = "\n\n".join(module_md(m) for m in mods)
        (OUT / f"{key}.qmd").write_text(f'---\ntitle: "{title}"\n---\n\n{body}\n')
        listed = ", ".join(f"`{m}`" for m in mods)
        index.append(f"| [{title}]({key}.qmd) | {listed} |")
    (OUT / "index.qmd").write_text("\n".join(index) + "\n")


if __name__ == "__main__":
    main()
