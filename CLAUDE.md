# satpp: guidelines for code changes

## Package layout

- `src/satpp/` is a uv-managed src-layout package.
- Relationships that are shared between models, or that are general rather than
  developed for one model, live in the subpackages `astronomy`, `light`, `optics`,
  `chlorophyll` and `physiology`.
- Each primary production model is one module in `satpp/models/`, and it imports
  the shared relationships rather than copying them.
- `satpp/models/__init__.py` exports every model function by name
  (`from satpp.models import vgpm`), which shadows the module of the same name. A
  new model function goes into its imports and `__all__`. Import helpers and
  constants from the model module (`from satpp.models.vgpm import pbopt`), and
  inside `models/` import from the submodule (`from .vgpm import vgpm`), never
  `from . import vgpm`.
- `satpp/hybrid.py` combines the PSM, CAFE, AbPM and WRM components.
- `satpp/diagnostics/` holds analysis helpers.
- Notebooks import from `satpp`. They never manipulate `sys.path`.

## Docstrings

Every package (`__init__.py`), module, class and function, including private
helpers, must have a docstring that follows the
[numpydoc convention](https://numpydoc.readthedocs.io/en/latest/format.html):

- A one-line summary ending with a period, followed by a blank line and an extended
  description when one is needed.
- `Parameters`, `Returns` (or `Yields`), and where relevant `Raises`, `See Also`,
  `Notes` and `References` sections.
- Give units in brackets after the description, e.g. `Daily PAR [mol photons m-2 d-1].`
- Cite the paper and the equation or table numbers that a function implements.
- Module docstrings of models state the model equations, the source papers, and any
  departure from the published description.

## Code style

The code follows NumPy's guidelines (PEP 8 and numpydoc), enforced with ruff
(see `[tool.ruff]` in `pyproject.toml`):

- Line length is 88 characters.
- The selected rules are pycodestyle (`E`, `W`), pyflakes (`F`), isort (`I`) and
  pydocstyle with the numpy convention (`D`).
- pep8-naming is not enforced. Physical symbols from the literature (`PAR`, `Ek`,
  `Kd`, `DL`) keep their names.
- Break long lines inside brackets with visual (aligned) indentation, and break
  before binary operators.
- Long numeric tables are wrapped at 88 columns. Do not reformat whole files with
  `ruff format`, because it puts each table entry on its own line.
- Use `# noqa: <code>` only when a name comes from a paper and changing it would
  change the public API (e.g. `I` in `asaoka20`).

## Documentation

- The Quarto site is configured in `_quarto.yml` and lives in `index.qmd` and `docs/`.
- Component and experiment pages in `docs/` are notebooks rendered with their stored
  outputs. Re-execute them after changing a model, and check that the numbers quoted
  in their text still hold.
- Every model page in `model_notebooks/` starts with an introduction and a "Using the
  model" section (the import, a short example call with the value it returns, and
  links to the code description), then the same four sections from
  `satpp.diagnostics.model_pages` (absorption, surface light, light with depth,
  production with depth), followed by the model-specific analysis. A new model needs
  an entry in `model_pages.MODELS`, the same sections on its page, and a row in
  `GROUPS` in `docs/scripts/make_model_tables.py`.
- Colour-mapped fields take their colormap and limits from `satpp.figure_settings`
  (`ABSORPTION`, `IRRADIANCE`, `ATTENUATION`, `PRODUCTION`, `RATIO`, `CORRELATION`).
  Do not set `cmap`, `vmin` or `vmax` in a figure; pass `vmin`/`vmax` to the scale
  when a figure needs other limits, e.g. a field in other units (`decade_limits`).
- In the text of the pages, refer to code by its import name (`satpp.models.vgpm`),
  not by its file path. If a model's numbers change, update the value quoted in its
  "Using the model" section.
- Papers are cited with Quarto citations from `references.bib` (style
  `limnology-and-oceanography.csl`): `Morel & Berthon [-@morel1989]` in the text,
  `[@lee2002; @lee2007]` in parentheses. A key is the first author's surname and the
  year, with a letter for a second paper of the same year (`arrigo1998b`). Add a new
  paper to `references.bib` with its DOI, and brace proper names in its title
  (`{Southern Ocean}`), because titles are set in sentence case. Every entry appears
  on the References page (`docs/references.qmd`); each page lists the papers it
  cites. Notes in `docs/scripts/model_notes.py` may use plain author-year citations,
  which `docs/scripts/citations.py` converts when the notes are written.
- The Code Description pages in `docs/code/` are generated from the docstrings.
  Docstrings cite papers in plain text.
- After changing a model, regenerate the interactive data
  (`uv run python docs/scripts/make_interactive_data.py`), the Code Description
  (`uv run python docs/scripts/make_reference.py`) and the model tables in
  `index.qmd` and `README.md` (`uv run python docs/scripts/make_model_tables.py`).

## Before committing

```sh
uv run ruff check src tests
uv run pytest
```

The regression test compares every model against `tests/reference_npp.json`. Only
regenerate the reference (`tests/make_reference.py`) when a change in the numbers is
intended, and say so in the commit message.
