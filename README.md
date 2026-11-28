# satpp
Primary production models driven with satellite-derived data, as an installable package
(`src/satpp`) managed with [uv](https://docs.astral.sh/uv/).

    src/satpp/
      astronomy/       solar geometry and day length (yearday-based `solar`, datetime-based `daylight`)
      light/           surface PAR spectrum, clear-sky surface irradiance, daily course of PAR,
                       propagation with depth
      optics/          pure water, CDOM and phytoplankton absorption, Case-1 IOPs from Chl,
                       diffuse attenuation (Lee, Morel, Austin & Petzold, Secchi), euphotic depth
      chlorophyll/     vertical Chl profiles, size classes (Brewin), Uitz et al. (2006) class profiles
      physiology/      P-I curves, quantum yield (Kiefer & Mitchell), photoacclimation, temperature
      models/          one module per primary production model (psm, cafe, abpm, wrm, cbpm, cbpm05,
                       morel91, arrigo08, marra03, vgpm, drpp, kiefer_mitchell, uitz10, belanger13,
                       hirawake, zoffoli18, arteaga16, hirata09, kameda05, ondrusek01, and the
                       geostationary goci_abpm, asaoka20, son05, kosc_vgpm)
      diagnostics/     tools that run several models side by side (light_fields)
      hybrid.py        mix-and-match of optics, light and physiology from PSM, CAFE, AbPM and WRM
      config.py        default PSM wavelength and depth grids
      units.py         unit conversions
    model_notebooks/   one notebook per model (light_field = PSM), plus the comparisons
                       light_curves, light_attenuation and pp_depth
      geostationary/   notebooks for the GOCI models
    hybrid.ipynb       validations, factorial comparison, CbPM2 and nutrient sections
    docs/              Quarto documentation: interactive pages, component and experiment
                       notebooks, API reference (site configuration in _quarto.yml)
    tests/             regression test of every model against stored values
    rust/              Rust port of parts of the PSM

Relationships that are shared between models, or were not developed for a particular model,
live in the subpackages; a model module keeps only what is specific to that model.

## Models

<!-- model-tables:start -->

Each model links to its entry in the API reference. The input features are the required arguments of the function; *lat, day* are the latitude and day of year, used for day length and the sun angle.

### Global depth-integrated models

| Model | Type | Input features | Reference |
|---|---|---|---|
| [`eppley85.eppley85`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.eppley85.eppley85) | Chl only | Chl | Eppley et al. 1985; Berger 1989 |
| [`morel_berthon89.morel_berthon89`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.morel_berthon89.morel_berthon89) | Chl × absorbed light | PAR, Chl | Morel & Berthon 1989 |
| [`vgpm.vgpm`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.vgpm.vgpm) | Chl × P–E | PAR, Chl, SST, lat, day | Behrenfeld & Falkowski 1997 |
| [`kameda05.kameda05`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.kameda05.kameda05) | Chl × P–E | PAR, Chl, SST, lat, day | Kameda & Ishizaka 2005 |
| [`howard_yoder.howard_yoder`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.howard_yoder.howard_yoder) | Chl × P–E | PAR, Chl, SST, MLD | Howard & Yoder 1997; Carr 2002 |
| [`balch92.balch92`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.balch92.balch92) | Chl × P–E | pigment, SST | Balch et al. 1992 |
| [`hirawake.hirawake`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.hirawake.hirawake) | Absorption × yield | PAR, a_ph(443), lat, day | Hirawake et al. 2011 |
| [`hirata09.hirata09`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.hirata09.hirata09) | Absorption × yield | a_ph(443) | Hirata et al. 2009 |
| [`cbpm05.cbpm05`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.cbpm05.cbpm05) | Carbon × growth | Chl, b_bp, PAR, Kd(490), MLD, lat, day | Behrenfeld et al. 2005 |
| [`arteaga16.arteaga16`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.arteaga16.arteaga16) | Carbon × growth | PAR, Chl, SST, NO3, MLD, Kd(490), lat, day | Arteaga et al. 2016 |

### Global depth-resolved models

| Model | Type | Input features | Reference |
|---|---|---|---|
| [`psm.daily`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.psm.daily) | Chl × P–E | Chl profile, date, PAR, α^B, P^B_m, lat | Platt & Sathyendranath 1988; Kulk et al. 2020 |
| [`morel91.morel91`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.morel91.morel91) | Chl × absorbed light | PAR, Chl, SST, lat, day | Morel 1991; Antoine & Morel 1996 |
| [`globcolour.globcolour`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.globcolour.globcolour) | Chl × absorbed light | PAR, Chl, SST, MLD, lat, day | Antoine & Morel 1996; Uitz et al. 2006 |
| [`smyth05.smyth05`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.smyth05.smyth05) | Chl × absorbed light | PAR, Chl, SST, lat, day | Smyth, Tilstone & Groom 2005 |
| [`uitz10.uitz10`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.uitz10.uitz10) | Chl × absorbed light | PAR, Chl, MLD, lat, day | Uitz et al. 2010 |
| [`kiefer_mitchell.kiefer_mitchell`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.kiefer_mitchell.kiefer_mitchell) | Absorption × yield | PAR, Chl | Kiefer & Mitchell 1983 |
| [`marra03.marra03`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.marra03.marra03) | Absorption × yield | PAR, Chl, SST | Marra, Ho & Trees 2003 |
| [`abpm.abpm`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.abpm.abpm) | Absorption × yield | PAR, a_ph(443), a_dg(443), b_bp(443), b_bp slope, lat, day | Lee et al. 1996; Wu et al. 2024 |
| [`ma14.ma14`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.ma14.ma14) | Absorption × yield | PAR, a_ph(443), Kd(490) | Ma et al. 2014 |
| [`cafe.cafe`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.cafe.cafe) | Absorption × yield | PAR, Chl, MLD, a_ph(443), a_dg(443), b_bp(443), b_bp slope, SST, lat, day | Silsbe et al. 2016 |
| [`drpp.drpp`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.drpp.drpp) | Chl × P–E | PAR, Chl, SST, lat, day | Sundararaman & Shanmugam 2023 |
| [`asanuma.asanuma`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.asanuma.asanuma) | Chl × P–E | PAR, Chl, SST, lat, day | Asanuma et al. 2000 |
| [`cbpm.cbpm2`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.cbpm.cbpm2) | Carbon × growth | Chl, b_bp, PAR, Kd(490), MLD, nitracline depth, day length | Westberry et al. 2008 |
| [`fox22.fox20`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.fox22.fox20) | Carbon × growth | PAR, Chl, MLD, lat, day | Fox et al. 2020 |
| [`fox22.fox22`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.fox22.fox22) | Carbon × growth | PAR, Chl, MLD, lat, day | Fox et al. 2022 |

### Regional models

| Model | Type | Input features | Reference |
|---|---|---|---|
| [`dierssen00.dierssen00`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.dierssen00.dierssen00) | Chl × P–E | PAR, Chl, lat, day | Dierssen, Vernet & Smith 2000 |
| [`tripathy12.tripathy12`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.tripathy12.tripathy12) | Chl × P–E | PAR, Chl, Zeu | Tripathy et al. 2012 |
| [`hoepffner94.hoepffner94`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.hoepffner94.hoepffner94) | Chl × P–E | PAR, Chl, lat, day | Hoepffner et al. 1994 |
| [`kahru09.kahru09`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.kahru09.kahru09) | Chl × P–E | PAR, Chl, SST, lat, day | Kahru et al. 2009 |
| [`arrigo08.arrigo98`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.arrigo08.arrigo98) | Carbon × growth | PAR, Chl, SST, lat, day | Arrigo et al. 1998 |
| [`brewin17.brewin17`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.brewin17.brewin17) | Chl × P–E | PAR, Chl, lat, day | Brewin et al. 2017 |
| [`brewin17.curran18`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.brewin17.curran18) | Chl × P–E | PAR, Chl, lat, day | Curran et al. 2018 |
| [`barnes14.barnes14`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.barnes14.barnes14) | Absorption × yield | PAR, a_ph(665), K_PAR | Barnes et al. 2014 |
| [`arrigo08.arrigo08`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.arrigo08.arrigo08) | Carbon × growth | PAR, Chl, SST, MLD, lat, day | Arrigo et al. 2008 |
| [`belanger13.belanger13`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.belanger13.belanger13) | Chl × absorbed light | PAR, Chl, lat, day | Bélanger et al. 2013 |
| [`hill13.hill13`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.hill13.hill13) | Chl only | Chl, Kd(490), MLD | Hill & Zimmerman 2010; Hill et al. 2013 |
| [`ondrusek01.ondrusek01`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.ondrusek01.ondrusek01) | Absorption × yield | PAR, Chl, lat, day | Ondrusek et al. 2001 |
| [`zoffoli18.zoffoli18`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.zoffoli18.zoffoli18) | Absorption × yield | PAR, a_ph(443), a_dg(443), b_bp(443), b_bp slope, SST, lat, day | Zoffoli, Lee & Marra 2018 |
| [`wrm.wrm`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.wrm.wrm) | Absorption × yield | PAR, a_ph(440), Kd(490), lat, day | Mili, Lohrenz et al. 2026 |

### Geostationary models

| Model | Type | Input features | Reference |
|---|---|---|---|
| [`son05.son05`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.son05.son05) | Chl × P–E | PAR, Chl, region, month, lat, day | Son et al. 2005 |
| [`goci_abpm.goci_abpm`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.goci_abpm.goci_abpm) | Absorption × yield | hourly PAR, a_ph(443), a_dg(443), b_bp(443), b_bp slope, lat, day | Wu et al. 2022 |
| [`asaoka20.asaoka20`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.asaoka20.asaoka20) | Chl × P–E | PAR, hourly Chl, K (satellite) | Asaoka et al. 2020 |
| [`kosc_vgpm.kosc_vgpm`](https://primaryproduction.github.io/satpp/docs/reference/models.html#satpp.models.kosc_vgpm.kosc_vgpm) | Chl × P–E | PAR, Chl, SST, lat, day | KOSC/KIOST; Yoon et al. 2012 |

<!-- model-tables:end -->

## Usage

    uv sync                      # create .venv with the package (editable), dev and notebook tools
    uv run pytest                # regression tests
    uv run jupyter lab           # notebooks

```python
from satpp.models import cafe, vgpm
from satpp.optics.case1 import giop_inputs

iop = giop_inputs(0.5)                       # GIOP-style IOPs from Chl
cafe.cafe(40.0, 0.5, 30.0, 45.0, 150, **iop, sst=15.0)
vgpm.vgpm(40.0, 0.5, 15.0, 45.0, 150)
```

`uv sync --extra data` adds xarray, pydap and netCDF4.

## Documentation

The documentation is a [Quarto](https://quarto.org) website. It renders the notebooks
with their stored outputs, so only Quarto is needed:

    quarto render                # writes the site to _site/
    quarto preview               # live preview

`docs/scripts/make_interactive_data.py` regenerates the data behind the interactive
pages, `docs/scripts/make_reference.py` the API reference and
`docs/scripts/make_model_tables.py` the model tables in this README and on the front
page; run them with `uv run` after changing the models.

The site is published at <https://primaryproduction.github.io/satpp/> on every push
to `main`.

