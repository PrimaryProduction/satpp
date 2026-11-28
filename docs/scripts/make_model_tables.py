"""Write the tables of models into the front page of the site and the README.

The models are listed in four groups (global depth-integrated, global
depth-resolved, regional and geostationary). Each row links the model function to
its entry in the API reference and gives the model type, the input features and
the reference. The input features are the required parameters of the function,
so they follow the code. The tables replace the text between the markers
``<!-- model-tables:start -->`` and ``<!-- model-tables:end -->`` in ``index.qmd``
and ``README.md``. Run from the repository root::

    uv run python docs/scripts/make_model_tables.py
"""
import importlib
import inspect
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SITE_URL = "https://primaryproduction.github.io/satpp/"
REFERENCE_PAGE = "docs/reference/models"
START, END = "<!-- model-tables:start -->", "<!-- model-tables:end -->"

CHL = "Chl only"
PE = "Chl × P–E"
ABS = "Chl × absorbed light"
YIELD = "Absorption × yield"
CARBON = "Carbon × growth"

# Group: [(function in satpp.models, model type, reference), ...]
GROUPS = {
    "Global depth-integrated models": [
        ("eppley85.eppley85", CHL, "Eppley et al. 1985; Berger 1989"),
        ("morel_berthon89.morel_berthon89", ABS, "Morel & Berthon 1989"),
        ("vgpm.vgpm", PE, "Behrenfeld & Falkowski 1997"),
        ("kameda05.kameda05", PE, "Kameda & Ishizaka 2005"),
        ("howard_yoder.howard_yoder", PE, "Howard & Yoder 1997; Carr 2002"),
        ("balch92.balch92", PE, "Balch et al. 1992"),
        ("hirawake.hirawake", YIELD, "Hirawake et al. 2011"),
        ("hirata09.hirata09", YIELD, "Hirata et al. 2009"),
        ("cbpm05.cbpm05", CARBON, "Behrenfeld et al. 2005"),
        ("arteaga16.arteaga16", CARBON, "Arteaga et al. 2016"),
    ],
    "Global depth-resolved models": [
        ("psm.daily", PE, "Platt & Sathyendranath 1988; Kulk et al. 2020"),
        ("morel91.morel91", ABS, "Morel 1991; Antoine & Morel 1996"),
        ("globcolour.globcolour", ABS, "Antoine & Morel 1996; Uitz et al. 2006"),
        ("smyth05.smyth05", ABS, "Smyth, Tilstone & Groom 2005"),
        ("uitz10.uitz10", ABS, "Uitz et al. 2010"),
        ("kiefer_mitchell.kiefer_mitchell", YIELD, "Kiefer & Mitchell 1983"),
        ("marra03.marra03", YIELD, "Marra, Ho & Trees 2003"),
        ("abpm.abpm", YIELD, "Lee et al. 1996; Wu et al. 2024"),
        ("ma14.ma14", YIELD, "Ma et al. 2014"),
        ("cafe.cafe", YIELD, "Silsbe et al. 2016"),
        ("drpp.drpp", PE, "Sundararaman & Shanmugam 2023"),
        ("asanuma.asanuma", PE, "Asanuma et al. 2000"),
        ("cbpm.cbpm2", CARBON, "Westberry et al. 2008"),
        ("fox22.fox20", CARBON, "Fox et al. 2020"),
        ("fox22.fox22", CARBON, "Fox et al. 2022"),
    ],
    "Regional models": [
        ("dierssen00.dierssen00", PE, "Dierssen, Vernet & Smith 2000"),
        ("tripathy12.tripathy12", PE, "Tripathy et al. 2012"),
        ("hoepffner94.hoepffner94", PE, "Hoepffner et al. 1994"),
        ("kahru09.kahru09", PE, "Kahru et al. 2009"),
        ("arrigo08.arrigo98", CARBON, "Arrigo et al. 1998"),
        ("brewin17.brewin17", PE, "Brewin et al. 2017"),
        ("brewin17.curran18", PE, "Curran et al. 2018"),
        ("barnes14.barnes14", YIELD, "Barnes et al. 2014"),
        ("arrigo08.arrigo08", CARBON, "Arrigo et al. 2008"),
        ("belanger13.belanger13", ABS, "Bélanger et al. 2013"),
        ("hill13.hill13", CHL, "Hill & Zimmerman 2010; Hill et al. 2013"),
        ("ondrusek01.ondrusek01", YIELD, "Ondrusek et al. 2001"),
        ("zoffoli18.zoffoli18", YIELD, "Zoffoli, Lee & Marra 2018"),
        ("wrm.wrm", YIELD, "Mili, Lohrenz et al. 2026"),
    ],
    "Geostationary models": [
        ("son05.son05", PE, "Son et al. 2005"),
        ("goci_abpm.goci_abpm", YIELD, "Wu et al. 2022"),
        ("asaoka20.asaoka20", PE, "Asaoka et al. 2020"),
        ("kosc_vgpm.kosc_vgpm", PE, "KOSC/KIOST; Yoon et al. 2012"),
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


def inputs(path):
    """List the input features of a model function.

    Parameters
    ----------
    path : str
        Function in `satpp.models`, as ``"module.function"``.

    Returns
    -------
    str
        The required parameters of the function, labelled with `LABELS` and
        separated by commas.
    """
    module, name = path.split(".")
    func = getattr(importlib.import_module(f"satpp.models.{module}"), name)
    params = [p for p in inspect.signature(func).parameters.values()
              if p.default is inspect.Parameter.empty
              and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
    names = [p.name for p in params]
    out = [LABELS[n] for n in names if n not in ("lat", "yd") and LABELS[n]]
    if "lat" in names:
        out.append("lat, day" if "yd" in names else "lat")
    return ", ".join(out)


def tables(link_base, heading="###"):
    """Write the four tables as Markdown.

    Parameters
    ----------
    link_base : str
        Start of the link to the reference page, either relative (site) or
        absolute (README), without the extension.
    heading : str, optional
        Markdown heading level of each group. Default ``"###"``.

    Returns
    -------
    str
        Markdown with one heading and table per group.
    """
    ext = ".qmd" if not link_base.startswith("http") else ".html"
    out = []
    for group, rows in GROUPS.items():
        out += [f"{heading} {group}", "",
                "| Model | Type | Input features | Reference |",
                "|---|---|---|---|"]
        for path, kind, ref in rows:
            link = f"{link_base}{ext}#satpp.models.{path}"
            out.append(f"| [`{path}`]({link}) | {kind} | {inputs(path)} | {ref} |")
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
    note = ("Each model links to its entry in the API reference. The input features "
            "are the required arguments of the function; *lat, day* are the latitude "
            "and day of year, used for day length and the sun angle.\n\n")
    replace_between_markers(ROOT / "index.qmd", note + tables(REFERENCE_PAGE))
    replace_between_markers(ROOT / "README.md",
                            note + tables(SITE_URL + REFERENCE_PAGE))


if __name__ == "__main__":
    main()
