# Original code from the model authors

Reference implementations kept as received, for checking the modules in
`satpp.models` against. They are not part of the package API and are not linted.

| File | Model | Source |
|---|---|---|
| `Brewin_etal_2017_PP_model.ipynb` | Brewin et al. (2017), `satpp.models.brewin17` | Bob Brewin, November 2026 |
| `Curran_etal_2018_PP_model.ipynb` | Curran et al. (2018), `satpp.models.curran18` | Bob Brewin, November 2026 |
| `opp_befa.c` | VGPM (Behrenfeld & Falkowski 1997), `satpp.models.vgpm` | Oregon State University Ocean Productivity site |
| `opp_eppley.c` | Eppley-VGPM (VGPM with the Eppley 1972 temperature function; not in `satpp`) | Oregon State University Ocean Productivity site |
| `opp_cbpm2.c` | CbPM2 (Westberry et al. 2008), `satpp.models.cbpm` | Oregon State University Ocean Productivity site |
| `opp_cafe.c` | CAFE (Silsbe et al. 2016), `satpp.models.cafe` | Oregon State University Ocean Productivity site |

The C files were downloaded from https://orca.science.oregonstate.edu (the
`vgpm`, `eppley`, `cbpm2` and `cafe` code pages) on 30 November 2026.

`satpp.models.brewin17` and `curran18` reproduce the two notebooks to round-off
with their default `numerics='original'`.
