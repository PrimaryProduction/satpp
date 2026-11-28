"""Write the tables of models into the front page of the site and the README.

The models are listed in four groups (global depth-integrated, global
depth-resolved, regional and geostationary). Each row links the model function to
its entry in the code description and gives the model type, the input features and a
link to the model notebook. The input features are the required parameters of
the function, so they follow the code. The tables replace the text between the markers
``<!-- model-tables:start -->`` and ``<!-- model-tables:end -->`` in ``index.qmd``
and ``README.md``. Run from the repository root::

    uv run python docs/scripts/make_model_tables.py
"""
import inspect
import re
from pathlib import Path

from satpp import models

ROOT = Path(__file__).resolve().parents[2]
SITE_URL = "https://primaryproduction.github.io/satpp/"
REFERENCE_PAGE = "docs/code/models"
START, END = "<!-- model-tables:start -->", "<!-- model-tables:end -->"

CHL = "Chl only"
PE = "Chl × P–E"
ABS = "Chl × absorbed light"
YIELD = "Absorption × yield"
CARBON = "Carbon × growth"

# Group: [(function in satpp.models, model type, notebook in model_notebooks/)]
GROUPS = {
    "Global depth-integrated models": [
        ("eppley85", CHL, "eppley85"),
        ("morel_berthon89", ABS, "morel_berthon89"),
        ("vgpm", PE, "vgpm"),
        ("kameda05", PE, "kameda05"),
        ("howard_yoder", PE, "howard_yoder"),
        ("balch92", PE, "balch92"),
        ("hirawake", YIELD, "hirawake"),
        ("hirata09", YIELD, "hirata09"),
        ("cbpm05", CARBON, "cbpm05"),
        ("arteaga16", CARBON, "arteaga16"),
    ],
    "Global depth-resolved models": [
        ("psm", PE, "light_field"),
        ("morel91", ABS, "morel91"),
        ("globcolour", ABS, "globcolour"),
        ("smyth05", ABS, "smyth05"),
        ("uitz10", ABS, "uitz10"),
        ("kiefer_mitchell", YIELD, "kiefer_mitchell"),
        ("marra03", YIELD, "marra03"),
        ("abpm", YIELD, "abpm"),
        ("ma14", YIELD, "ma14"),
        ("cafe", YIELD, "cafe"),
        ("drpp", PE, "drpp"),
        ("asanuma", PE, "asanuma"),
        ("cbpm2", CARBON, "cbpm2"),
        ("fox20", CARBON, "fox22"),
        ("fox22", CARBON, "fox22"),
    ],
    "Regional models": [
        ("dierssen00", PE, "dierssen00"),
        ("tripathy12", PE, "tripathy12"),
        ("hoepffner94", PE, "hoepffner94"),
        ("kahru09", PE, "kahru09"),
        ("arrigo98", CARBON, "arrigo98"),
        ("brewin17", PE, "brewin17"),
        ("curran18", PE, "brewin17"),
        ("barnes14", YIELD, "barnes14"),
        ("arrigo08", CARBON, "arrigo08"),
        ("belanger13", ABS, "belanger13"),
        ("hill13", CHL, "hill13"),
        ("ondrusek01", YIELD, "ondrusek01"),
        ("zoffoli18", YIELD, "zoffoli18"),
        ("wrm", YIELD, "wrm"),
    ],
    "Geostationary models": [
        ("son05", PE, "geostationary/son05"),
        ("goci_abpm", YIELD, "geostationary/goci_abpm"),
        ("asaoka20", PE, "geostationary/asaoka20"),
        ("kosc_vgpm", PE, "geostationary/kosc_vgpm"),
    ],
}

# Parameter name -> how the input is written in the tables. Latitude and day of
# year are written together as "lat, day" at the end of the list.
LABELS = {
    "PAR": "PAR", "par": "PAR", "irr": "PAR", "PAR_t": "hourly PAR",
    "chl": "Chl", "chl_hourly": "hourly Chl", "csat": "pigment",
    "chl_profile": "Chl profile", "sst": "SST", "mld": "MLD",
    "aph_443": "a_ph(443)", "aph443": "a_ph(443)", "aph440": "a_ph(440)",
    "aph665": "a_ph(665)", "adg_443": "a_dg(443)", "bbp_443": "b_bp(443)",
    "bbp_s": "b_bp slope", "bbp": "b_bp", "kd490": "Kd(490)", "k490": "Kd(490)",
    "kpar": "K_PAR", "k_sat": "K (satellite)", "zeu": "Zeu",
    "zno3": "nitracline depth", "nitrate": "NO3", "daylength": "day length",
    "region": "region", "month": "month", "dtm": "date",
    "alpha_b": "α^B", "pbm": "P^B_m", "kw": None,
}


def inputs(func):
    """List the input features of a model function.

    Parameters
    ----------
    func : callable
        Model function.

    Returns
    -------
    str
        The required parameters of the function, labelled with `LABELS` and
        separated by commas.
    """
    params = [p for p in inspect.signature(func).parameters.values()
              if p.default is inspect.Parameter.empty
              and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
    names = [p.name for p in params]
    out = [LABELS[n] for n in names if n not in ("lat", "yd") and LABELS[n]]
    if "lat" in names:
        out.append("lat, day" if "yd" in names else "lat")
    return ", ".join(out)


def tables(base, heading="###"):
    """Write the four tables as Markdown.

    Parameters
    ----------
    base : str
        Start of the links, ``""`` for the site (relative links to the sources)
        or the site URL for the README (links to the rendered pages).
    heading : str, optional
        Markdown heading level of each group. Default ``"###"``.

    Returns
    -------
    str
        Markdown with one heading and table per group.
    """
    ref_page, nb_ext = ((REFERENCE_PAGE + ".html", ".html") if base
                        else (REFERENCE_PAGE + ".qmd", ".ipynb"))
    out = []
    for group, rows in GROUPS.items():
        out += [f"{heading} {group}", "",
                "| Model | Type | Input features | Notebook |",
                "|---|---|---|---|"]
        for name, kind, notebook in rows:
            func = getattr(models, name)
            ref = f"{base}{ref_page}#{func.__module__}.{func.__name__}"
            nb = f"{base}model_notebooks/{notebook}{nb_ext}"
            out.append(f"| [`{name}`]({ref}) | {kind} | {inputs(func)} "
                       f"| [{notebook.split('/')[-1]}]({nb}) |")
        out.append("")
    return "\n".join(out)


def replace_between_markers(path, text):
    """Replace the text between the table markers in a file.

    Parameters
    ----------
    path : pathlib.Path
        File to change.
    text : str
        New text between the markers.

    Raises
    ------
    ValueError
        If the file does not contain both markers.
    """
    old = path.read_text()
    pattern = re.compile(re.escape(START) + ".*?" + re.escape(END), re.S)
    if not pattern.search(old):
        raise ValueError(f"{path} has no {START} ... {END} markers")
    new = pattern.sub(lambda _: f"{START}\n\n{text}\n{END}", old)
    path.write_text(new)


def main():
    """Write the tables into ``index.qmd`` and ``README.md``."""
    note = ("Every model is a function in `satpp.models`, imported by the name in the "
            "Model column:\n\n"
            "```python\nfrom satpp.models import eppley85, vgpm, cafe\n```\n\n"
            "The name links to its entry in the code description. The input features "
            "are the required arguments of the function; *lat, day* are the latitude "
            "and day of year, used for day length and the sun angle.\n\n")
    replace_between_markers(ROOT / "index.qmd", note + tables(""))
    replace_between_markers(ROOT / "README.md", note + tables(SITE_URL))


if __name__ == "__main__":
    main()
