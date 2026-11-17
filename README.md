# pp_models
Primary production models driven with satellite-derived data.

    models/            one Python module per model (an importable package: `from models import cafe`)
    model_notebooks/   one notebook per model (light_field = PSM, cafe, abpm, wrm, morel91,
                       arrigo08, marra03, vgpm, drpp, kiefer_mitchell, cbpm05, uitz10,
                       belanger13, hirawake, zoffoli18, arteaga16, hirata09, kameda05,
                       ondrusek01)
      geostationary/   GOCI / GOCI-II models: goci_abpm (Wu et al. 2022), asaoka20,
                       son05, kosc_vgpm (YSVGPM and Kameda-Ishizaka for Korean waters)
    hybrid.py          mix-and-match of optics, light and physiology from PSM, CAFE, AbPM and WRM
    hybrid.ipynb       validations, factorial comparison, CbPM2 and nutrient sections

The notebooks add the repository root to `sys.path`, so they run without installing the
package; `pixi install` also installs `models` in editable mode.
