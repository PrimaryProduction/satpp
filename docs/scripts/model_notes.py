"""Notes on the model pages, and the page that collects them.

Each model page ends with a Notes section. It lists problems found in the papers or
in published code, information that is missing and had to be replaced, and other
points worth knowing before using the model. The notes are kept here, in one place,
and this script writes them into the notebooks and into ``docs/models/notes.qmd``.

Run from the repository root after editing a note or rebuilding a model page::

    uv run python docs/scripts/model_notes.py

The Notes cell of each notebook is tagged ``notes`` and is replaced on every run, so
the script can be run any number of times. No notebook is re-executed. Author-year
citations in the notes are written as Quarto citations (see ``citations.py``).
"""

import json
import re
from pathlib import Path

from citations import cite

ROOT = Path(__file__).resolve().parents[2]

KINDS = {
    "paper": "Issues in the papers",
    "missing": "Missing information",
    "code": "Issues in code",
    "note": "Worth knowing",
}

NOTES = {
    "model_notebooks/eppley85.ipynb": {
        "note": [
            "The Berger (1989) coefficients are taken from the SeaWiFS productivity "
            "report (Falkowski et al. 1998, section 2.2.1.1), not from the original "
            "book chapter.",
            "The model has no light, temperature or depth. It is the baseline for "
            "what the other models gain from their forcing.",
        ],
    },
    "model_notebooks/morel_berthon89.ipynb": {
        "note": [
            "ψ* is the constant 0.07 m² (g Chl)⁻¹ of Morel (1978). Antoine et al. "
            "(1996) take ψ* from look-up tables of the full Morel (1991) model "
            "instead. Our Morel (1991) module implies a ψ* of 0.20 to 0.35, three to "
            "five times the constant.",
            "Production is linear in light, so the dim winter scenario gets one of "
            "the lowest values in the catalogue.",
        ],
    },
    "model_notebooks/vgpm.ipynb": {
        "code": [
            "Since February 2023 the OSU code (`opp_befa.c`) takes Zeu from surface "
            "Chl with the Morel et al. (2007) cubic instead of Morel & Berthon "
            "(1989). `version=\"osu\"` follows the current code. The default keeps "
            "the paper's Morel & Berthon depth. In the standard scenarios the OSU "
            "version gives 9 % more in the gyre and 10 % less in the bloom.",
        ],
        "note": [
            "The module follows the OSU Ocean Productivity code before 2023. The "
            "depth-resolved form of Behrenfeld & Falkowski (1997) is not included "
            "here. DRPP is a refit of that idea and has its own page.",
        ],
    },
    "model_notebooks/kameda05.ipynb": {
        "paper": [
            "Eq. 9 is printed with +8.0×10⁻⁵ T³ in the large-cell term. Eqs. 11–12, "
            "which are derived from it, have −8.0×10⁻⁵, and only the minus sign "
            "reproduces Fig. 3. The minus sign is used. Joo et al. (2015) also print "
            "the minus sign.",
        ],
        "missing": [
            "The paper leaves the small-cell Chl to the user (an envelope in Fig. 2, "
            "0.05 to 0.5 mg m⁻³). The default here is 0.2 mg m⁻³.",
        ],
        "note": [
            "Joo et al. (2015) ran the same model for the East/Japan Sea with "
            "Zeu = 4.6/Kd(490) from MODIS. It is the `kd490` option, not a separate "
            "model.",
        ],
    },
    "model_notebooks/howard_yoder.ipynb": {
        "paper": [
            "Table 3 of the MODIS ATBD writes α as \"1.1*24=2.64\", but 1.1 × 24 "
            "is 26.4. The ATBD text gives an hourly 0.11 times 24, so 2.64 is used.",
            "The round-robin papers describe the Carr (2002) depth as the euphotic "
            "depth of Behrenfeld & Falkowski (1997). Carr (2002) herself uses "
            "ln(100)/K_PAR, and the module follows her.",
        ],
        "note": [
            "The C:Chl of 60 listed in the ATBD is not used in any of its equations.",
            "E0 is the 24 h mean PAR in W m⁻², because α and Pmax are hourly rates "
            "times 24.",
        ],
    },
    "model_notebooks/balch92.ipynb": {
        "paper": [
            "Eq. 12 is printed with 8.87×10⁻¹. That gives a Chl fraction p below 0 "
            "under 0.16 mg m⁻³ and above 1 over 2.2 mg m⁻³, while the paper reports "
            "a mean p of 0.76. The module uses 8.87×10⁻². The printed value is "
            "available as `p_slope=0.887` and gives negative production in the gyre.",
        ],
        "note": [
            "P^B_m falls with temperature, so the gyre gets only 11 mg C m⁻² d⁻¹ and "
            "cold winter water comes out above the VGPM.",
        ],
    },
    "model_notebooks/hirawake.ipynb": {
        "missing": [
            "The 2011 Polar Biology (Southern Ocean) coefficients are not in the JAXA "
            "ATBD and were not available. The module implements the GCOM-C version "
            "of the ATBD (ver. 3.3).",
            "The ATBD uses the SGLI euphotic depth product. Here Zeu comes from "
            "Kd(490) with Morel et al. (2007) unless it is given.",
        ],
        "note": [
            "The three PAR ranges make P_opt C jump where daily PAR crosses 20 and "
            "40 mol photons m⁻² d⁻¹.",
        ],
    },
    "model_notebooks/hirata09.ipynb": {
        "note": [
            "This is a surface model (above 10 m). The paper says the linear "
            "relation does not hold through the water column, so there is no column "
            "production.",
            "The offset makes the rate zero below a_ph(443) = 0.005 m⁻¹, which is "
            "the clearest gyre water.",
        ],
        "missing": [
            "The size classes come from the absorption-based classification of "
            "Hirata et al. (2008), which is not reproduced. The rate itself does not "
            "depend on the class.",
        ],
    },
    "model_notebooks/cbpm05.ipynb": {
        "paper": [
            "The paper uses one symbol, I0, for the hourly light in Ig and for the "
            "daily light in the VGPM term h(I0). Here Ig uses daily PAR divided by "
            "day length and h uses daily PAR. This is an interpretation.",
        ],
        "note": [
            "The paper does not cap μ, and μ exceeds the nominal 2 d⁻¹ when the "
            "satellite Chl:C is above the envelope. `mu_cap` can impose a cap.",
            "b_bp at 443 nm is used for the paper's 440 nm.",
        ],
    },
    "model_notebooks/arteaga16.ipynb": {
        "missing": [
            "The 2014 and 2016 papers give the uptake law, the chloroplast cost and "
            "the f_V optimisation only by reference to Pahlow et al. (2013). They "
            "were read from that paper. The numerical Chl:C matches the Lambert-W "
            "formula of Arteaga et al. (2014) to five decimals.",
            "The Chl maintenance cost R_M = 0.1 d⁻¹ is from the 2014 paper. It is "
            "not listed in 2016.",
        ],
        "note": [
            "Arteaga et al. (2016) report Chl:C and phytoplankton carbon, not NPP. "
            "The column NPP here borrows the CbPM step C μ Zeu h(PAR) (Behrenfeld et "
            "al. 2005), which is not part of the 2016 paper.",
        ],
    },
    "model_notebooks/dierssen00.ipynb": {
        "paper": [
            "In the scan we could read, the exponent of the euphotic depth relation "
            "(Eq. 2) is 0.36 with the sign illegible. The module uses −0.36, so that "
            "Zeu shoals as Chl rises. Check this against the printed paper.",
        ],
        "note": [
            "There is no temperature dependence and no 0.66125 factor. The fitted "
            "light function carries the shape of the production profile. The paper "
            "notes that a constant light factor of 0.64 costs about 5 % of the "
            "explained variance.",
        ],
    },
    "model_notebooks/tripathy12.ipynb": {
        "paper": [
            "The median P^B_opt of 62.12 mg C (mg Chl)⁻¹ d⁻¹ is a daily rate from "
            "24 h incubations, while the VGPM P^B_opt is hourly and multiplied by "
            "the day length. The module divides by the day length, so the day "
            "length drops out. Using 62.12 as an hourly rate would raise production "
            "by a factor of the day length.",
        ],
        "missing": [
            "The paper takes Zeu from reflectance with QAA. Here Zeu is an input, "
            "and the pages use the Case-1 value. Without its own Zeu the model "
            "differs from the VGPM only through the fixed rate.",
        ],
        "note": [
            "The paper also tuned the Tassan Chl algorithm to Ariake Bay. That "
            "belongs to the input, not to the production model.",
        ],
    },
    "model_notebooks/kahru09.ipynb": {
        "paper": [
            "The paper prints \"10^(LOG10(VGPM)) − 0.1924\", which subtracts "
            "0.19 mg C m⁻² d⁻¹. The text says the mean bias in log space is removed, "
            "so the offset is put inside the power of ten (VGPM-CAL = 0.642 VGPM).",
            "The paper says the adjusted model has slope 1.0 against the in situ "
            "data, while the VGPM has 0.662. A constant offset in log space cannot "
            "change the slope, so that statement cannot be reproduced from the "
            "published formula.",
        ],
        "note": [
            "The CalCOFI comparison scaled half-day (dawn to noon) incubations by "
            "1.8 to full-day production.",
        ],
    },
    "model_notebooks/hill13.ipynb": {
        "paper": [
            "Hill et al. (2013) print IPP = (1.04 + 0.86 log10 Chl) z, without the "
            "power of ten. Taken literally it is ten times too low at 1 mg m⁻³ and "
            "negative below 0.06 mg m⁻³. The module reads it as a log-log fit, "
            "which agrees with the in situ fit of the same paper at 1 mg m⁻³.",
        ],
        "note": [
            "Lee et al. (2015) ran the model as Arctic model 29 and cite it as "
            "Matrai et al. (2013).",
            "The integration depth is the shallower of the MLD and Zeu, as in the "
            "pan-Arctic estimates. The MLD alone exceeds 1000 m in the Nordic Seas.",
        ],
    },
    "model_notebooks/zoffoli18.ipynb": {
        "paper": [
            "Eq. 8 (φ_m from SST at HOT) is printed but was not used by the authors "
            "(R² = 0.17), so it is not offered.",
        ],
        "note": [
            "Both dynamic K_φ fits go negative in dim light (BATS below 8.1 and HOT "
            "below 2.9 mol photons m⁻² d⁻¹). The module floors K_φ at 0.001, which "
            "all but stops production in the winter scenario.",
            "The fits come from two subtropical stations (SST about 19 to 28 °C). "
            "In cold water the BATS φ_m climbs towards its 0.125 cap.",
            "The paper integrated to fixed depths (125 m at HOT, 120 m at BATS). "
            "Here the cut-off is a light level (`zeu_frac`).",
        ],
    },
    "model_notebooks/wrm.ipynb": {
        "missing": [
            "WRM uses measured absorption shapes and P–E parameters. The satellite "
            "version (WRMe) gets the P–E parameters from Kd(490), and the "
            "absorption shape here is Lee et al. (1998) unless one is given.",
            "Kd(λ) comes from Kd(490) with Austin & Petzold (1986), because the "
            "satellite version has only Kd(490).",
        ],
        "note": [
            "Eq. 13 is a fit to four water-mass cluster means in the northern Gulf "
            "of Mexico (estuary to outer shelf). In clear oligotrophic water "
            "(Kd(490) near 0.02 m⁻¹) it is an extrapolation and gives φ near 0.008.",
        ],
    },
    "model_notebooks/light_field.ipynb": {
        "missing": [
            "Kulk et al. (2020) assign P^B_m and α^B by Longhurst province and "
            "season (their Table 1, from 8,676 P–E experiments) and scale a Gaussian "
            "Chl profile for 57 provinces and four seasons to the satellite Chl. "
            "Neither the province tables nor a Longhurst province map are in the "
            "repository yet, so the parameters are inputs.",
        ],
        "code": [
            "`models/psm.py` replaces an earlier, unfinished port that referenced "
            "undefined names.",
        ],
        "note": [
            "α^B in the units of Kulk et al. (2020), per µmol m⁻² s⁻¹, needs "
            "`alpha_units=\"umol\"`. With the default legacy units, per W m⁻², the "
            "slope is underestimated by a factor of 4.6.",
            "The Gaussian profile function is called `sinusodal_profile` for "
            "historical reasons.",
        ],
    },
    "model_notebooks/morel91.ipynb": {
        "missing": [
            "Morel (1991) used one mean a*(λ). The default is the Bricaud et al. "
            "(1998) shape at Chl = 1 mg m⁻³.",
            "Morel (1991) used the Morel (1988) Kd table. This module uses Lee et "
            "al. (2005) from Case-1 IOPs. The Morel (1988) table is now in the "
            "package as the `light=\"morel88\"` option of `smyth05`.",
            "Not yet checked against the Antoine & Morel (1996) look-up tables.",
        ],
        "note": [
            "With `astar=\"chl\"` the saturated rate scales with a*max and reaches "
            "about 30 mg C (mg Chl)⁻¹ h⁻¹ at Chl = 0.07 and 26 °C, several times "
            "observed values.",
        ],
    },
    "model_notebooks/globcolour.ipynb": {
        "missing": [
            "The CMEMS QUID and SQO give no equations, and the processor is not "
            "public. The module is a reconstruction from the two cited papers "
            "(Antoine & Morel 1996 and Uitz et al. 2006).",
            "Kd(λ) follows Lee et al. (2005) from Case-1 IOPs, not the Morel (1997) "
            "optics that the SQO also cites. Satellite Kd(PAR) is not used.",
            "The Uitz profile is the sum of the class profiles, not the total-Chl "
            "profile. The surface light is a clear-sky spectrum, not the Tanré et "
            "al. (1979) atmosphere of Antoine & Morel (1996).",
        ],
        "note": [
            "The MLD acts only as a switch between the stratified and the uniform "
            "profile. In the gyre production drops by 28 % when the MLD passes "
            "100 m, so errors in the MLD product matter near the switch.",
        ],
    },
    "model_notebooks/smyth05.ipynb": {
        "missing": [
            "Neither the 364,500-entry look-up table (PLUT) nor the code is public. "
            "The module rebuilds the model from the equations of the paper.",
            "Kd(λ, z) came from HYDROLIGHT v3 runs. It is replaced by Lee et al. "
            "(2005) from the same IOPs and sun position, or by the Morel (1988) "
            "table (`light=\"morel88\"`).",
            "a*max and φ_μmax follow Morel et al. (1996), and later PML papers say "
            "they are functions of Chl. No paper we could read gives the functions, "
            "so the default is the standard run of Morel (1991), a*max = 0.033. "
            "Morel et al. (1996) would settle this.",
        ],
        "note": [
            "Not yet compared with CASIX or other PML output.",
            "With `astar=\"chl\"` a*max reaches 0.15 m² (mg Chl)⁻¹ at Chl = 0.07 and "
            "the saturated rates are well above observed ones.",
        ],
    },
    "model_notebooks/uitz10.ipynb": {
        "missing": [
            "Uitz et al. (2010) ran the Morel spectral model with class-specific "
            "a*(λ) and φ_max from a web appendix that was not available. The module "
            "uses the class-specific P–E parameters of Uitz et al. (2008) in a "
            "broadband exponential P–E curve instead.",
        ],
    },
    "model_notebooks/kiefer_mitchell.ipynb": {
        "note": [
            "The constants were fitted to the diatom Thalassiosira weissflogii in "
            "culture. Using them for natural assemblages is the step later models "
            "took.",
            "The paper is a culture model. The light field (one K_PAR from Chl, "
            "E0 = Ed/0.8, integration to 1 %) is a choice made here.",
        ],
    },
    "model_notebooks/marra03.ipynb": {
        "code": [
            "In the report's MATLAB code the integration depth `dp` is used but only "
            "defined in a commented-out line (50 layers, to 98 m). The 1 % light "
            "layer is computed and never used. The default here is all 50 layers.",
            "Each layer is attenuated with its own K_PAR instead of the mean over "
            "the layer. This is kept.",
            "For Chl above 0.4 mg m⁻³ the Gaussian adds only 0.017 mg m⁻³, so the "
            "profile is uniform. For oligotrophic water it adds a maximum of "
            "0.44 mg m⁻³ at 75 m, which can be ten times the surface value.",
        ],
        "paper": [
            "The code uses φ_max = 0.03. The text gives 0.06 for the North Atlantic "
            "and 0.03 to 0.04 for the Arabian Sea.",
        ],
    },
    "model_notebooks/abpm.ipynb": {
        "paper": [
            "Wu et al. (2024) list ν in mol photons m⁻² d⁻¹. As a coefficient of "
            "PAR in an exponent it must be in m² d mol⁻¹.",
        ],
        "missing": [
            "Zoffoli et al. (2018) use a HydroLight surface spectrum (their Table "
            "A1). The ASTM G173 shape is used here, with no surface loss.",
            "The coefficients of the `kd_model=\"lee2013\"` option are as commonly "
            "cited and have not been checked against Lee et al. (2013).",
        ],
        "note": [
            "The Lee et al. (1998) a_ph model goes negative in the green and red "
            "for small a_ph(443). Values are clipped at zero.",
            "Wu et al. (2021) suggest a 0.5 % light depth for Zeu "
            "(`zeu_frac=0.005`). The default is 1 %.",
        ],
    },
    "model_notebooks/ma14.ipynb": {
        "missing": [
            "The paper used the GIOP a_ph product, a cloud-corrected SBDART surface "
            "spectrum and the Lee et al. (2007) Zeu. Here a_ph comes from a_ph(443) "
            "with Lee et al. (1998) or from band values, the surface spectrum is "
            "the ASTM shape, and Zeu is the 1 % light depth.",
            "The nitracline comes from the World Ocean Atlas in the paper. It is an "
            "input here, and the standard scenarios use a crude two-value rule.",
        ],
    },
    "model_notebooks/cafe.ipynb": {
        "paper": [
            "The irradiance in tanh(E_K/E) is a dose per unit fraction of daylight, "
            "while E_K is a rate. Paper and C code share this. `fix_daylength` "
            "divides by the day length.",
            "Eq. 13 only gives realistic E_K when PAR/DL is read in mol m⁻² h⁻¹.",
            "The paper does not mention Kd(PAR) from Kd(490) (Morel et al. 2007) or "
            "define Zeu as the 0.1 mol m⁻² d⁻¹ isolume. Both come from the C code.",
        ],
        "code": [
            "The C code multiplies the spectral correction by 1.3, which is not in "
            "Eq. 16 (`spectral_factor`).",
            "The C code raises a_φ below the MLD but does not recompute the "
            "irradiance in tanh(), although the paper says both are recomputed "
            "(`fix_light_below_mld`).",
            "The C code uses 51 time steps and the paper 101 (`nt`).",
            "The C code returns negative NPP or NaN for daily PAR below 0.105 mol "
            "m⁻² d⁻¹, at polar night, or for non-positive a_φ(443). The module "
            "returns NaN.",
        ],
        "note": [
            "With the default flags the module reproduces `opp_cafe.c` to about "
            "1e-9.",
        ],
    },
    "model_notebooks/drpp.ipynb": {
        "missing": [
            "The paper uses measured profiles. K_PAR, from Kd(490) with Morel et al. "
            "(2007), and the Chl profile (uniform by default) are supplied here.",
        ],
        "note": [
            "The P^B_opt regressions M2 to M8 disagree strongly outside the range "
            "they were fitted on. M6 and M8 go negative in cold, dark, Chl-rich "
            "water (M8 = −2.7 at −1 °C, Chl = 30 mg m⁻³ and PAR = 5).",
        ],
    },
    "model_notebooks/asanuma.ipynb": {
        "paper": [
            "The Case-2 version of Asanuma et al. (2003) regresses Kd on Chl with "
            "a form that gives 0.16 m⁻¹ at low Chl and negative values above "
            "9 mg m⁻³, and the sign of its correction would make turbid water "
            "clearer. It is not implemented.",
            "The 2003 paper is inconsistent with the 2000 paper in places. The 2000 "
            "paper is followed (PAR in Ein m⁻² d⁻¹ and a P^B ceiling of 20).",
        ],
        "missing": [
            "The integration depth is not given. The column is integrated to the "
            "0.1 % light depth of Eq. 3.",
        ],
        "note": [
            "The light-limited slope a can be negative at low PAR and low or high "
            "temperature. P^B is then set to zero.",
            "Light depends only on Chl, with a water term of 0.039 m⁻¹.",
        ],
    },
    "model_notebooks/cbpm2.ipynb": {
        "code": [
            "For an MLD of 1 m or less the C code reads index −1 at the first depth "
            "(undefined behaviour). Here the first layer below the mixed layer "
            "starts from the surface values.",
            "The C code returns the sentinel −9999 for a euphotic zone deeper than "
            "pure water allows. The module returns NaN (`sentinel=True` restores "
            "−9999).",
        ],
        "note": [
            "With default arguments the module reproduces `opp_cbpm2.c` (revision "
            "01-25-2023) to round-off.",
            "In clear water b_bp is only about twice the 0.00035 offset, so carbon "
            "is very sensitive to b_bp errors. Production is less sensitive, "
            "because the change in Chl:C works in the opposite direction.",
        ],
    },
    "model_notebooks/fox22.ipynb": {
        "paper": [
            "Fox et al. (2020) printed the θ and μ equations with errors. The signs "
            "and form are those of the 2021 corrigendum.",
            "The Supporting Information of Fox et al. (2022) changes the 2020 "
            "calculation in two ways that are not in the main text. θ_DM replaces "
            "θ_PaM below the mixed layer, and NPP is integrated to the 0.1 % light "
            "depth.",
        ],
        "missing": [
            "The papers used underway PAR at 1 min resolution. Here PAR is the "
            "daylight mean, daily PAR divided by day length.",
            "The absorption ratio a_nw(690)/a_nw(580) needs hyperspectral "
            "absorption (in situ, or PACE OCI). The default ratio is 1.",
            "Fox et al. (2022) used the iron-limited form only where FRRf showed "
            "iron stress. Here it is a switch.",
        ],
        "note": [
            "In the winter scenario Fox 2022 is 4.4 times the VGPM, the highest "
            "winter value in the catalogue. The growth model drives this.",
        ],
    },
    "model_notebooks/belanger13.ipynb": {
        "missing": [
            "The Matsuoka et al. (2011) Arctic absorption coefficients are not in "
            "the paper. Bricaud et al. (1998) is used.",
            "Case-1 IOPs replace the QAA retrievals, and daily PAR spread as "
            "cos(zenith) replaces the SBDART cloud tables.",
        ],
        "note": [
            "PUR is normalised by a_ph(443), not by the maximum, as in the paper.",
            "E_k uses the Arrigo-type photoacclimation of Arrigo et al. (2008) at "
            "the daily mean PUR of each depth, without mixed-layer averaging.",
        ],
    },
    "model_notebooks/arrigo08.ipynb": {
        "paper": [
            "The paper writes B with \"log\". log10 is used, because it reproduces "
            "the stated Ek'min and gives realistic acclimation. With ln, Ek' never "
            "leaves its minimum.",
            "Eq. 1 as extracted reads exp[0.033 (z − MLD)], which grows with depth. "
            "The decaying form is used. The paper notes results are insensitive to "
            "this choice.",
            "Ek'min comes out as 26.7 µmol m⁻² s⁻¹ against 26.4 in the paper.",
        ],
        "missing": [
            "The Ross Sea a*ph(λ) of Arrigo et al. (1998) is not tabulated. "
            "Bricaud et al. (1998) is used.",
            "b_bp follows a Morel & Maritorena (2001)-type relation. The paper cites "
            "Smith & Baker (1981).",
        ],
    },
    "model_notebooks/arrigo98.ipynb": {
        "missing": [
            "The half-saturation constants of the nitrate and silicic acid limitation "
            "are not reproduced. The nutrient term is an input, nutrient-replete by "
            "default.",
            "As in the 2008 version, the Ross Sea absorption spectrum is replaced by "
            "Bricaud et al. (1998).",
        ],
        "note": [
            "The model is for waters south of 50° S. The standard scenarios show how "
            "it behaves elsewhere.",
        ],
    },
    "model_notebooks/brewin17.ipynb": {
        "paper": [
            "Eq. 17 as printed multiplies the local K(z) by z, so the light at depth "
            "depends on the Chl at that depth only. It gives 109, 51 and 18 mg C m⁻² "
            "d⁻¹ in the worked example, against 140, 65 and 27 in the paper. The "
            "authors' code attenuates layer by layer, which is the optical depth "
            "∫K dz. `light=\"printed\"` gives the literal equation.",
            "The papers are ambiguous on <B>, the mean Chl that scales K. Brewin et "
            "al. (2017) call it the mean of the profile and Curran et al. (2018) the "
            "mean within the euphotic zone. The authors' code uses the mean of the "
            "profile to 1.5 Zp.",
            "Curran et al. (2018) give their own Chl profile parameters in Section "
            "3.4 (S = 0.432, B_m = 10^(−0.8 log10 B_s − 0.04), ζ_m = 0.492 and "
            "σ = 0.166), not in Table 1 with the photosynthesis parameters.",
        ],
        "code": [
            "The authors' code integrates on coarse grids, 21 depths to 1.5 Zp and "
            "13 times from sunrise to sunset. The shelf code steps in whole hours "
            "from sunrise and so stops up to an hour before sunset. The default "
            "`numerics=\"original\"` follows the code. `numerics=\"fine\"` raises "
            "production by 5 % in the worked example and 7 % in the shelf example.",
        ],
        "note": [
            "Bob Brewin provided Python notebooks of both models. The module "
            "reproduces them to round-off, including the day length from the upper "
            "limb of the sun with refraction.",
            "Curran et al. (2018) take their size-class parameters from Brewin et "
            "al. (2017b, Front. Mar. Sci.) and always use the stratified profile.",
        ],
    },
    "model_notebooks/barnes14.ipynb": {
        "paper": [
            "The printed column equation (Eq. 7b) takes the log of the integral and "
            "puts the integral inside the regression, which mixes units. The module "
            "integrates the depth-resolved regression, as the text describes.",
        ],
        "missing": [
            "The paper does not say how E_PAR(z) was computed. The module uses "
            "E_PAR(0) exp(−K_PAR z) with K_PAR as an input.",
            "The parameters of the seasonal Weibull a_ph profiles are not given. "
            "The shapes are read from Fig. 7 and are approximate.",
        ],
        "note": [
            "The model was calibrated at one coastal station (L4) with in situ a_ph. "
            "Elsewhere it needs a_ph(665) from an IOP inversion or from Chl.",
        ],
    },
    "model_notebooks/hoepffner94.ipynb": {
        "missing": [
            "The paper used Gregg & Carder (1990) with province atmospheres (Table "
            "1). The PSM clear-sky model scaled to daily PAR is used instead.",
            "The JRC global model (Mélin & Hoepffner 2004) uses the same formalism. "
            "Its P–E parameters by biome, season and province are in the JRC "
            "report (Tables 1.1 to 1.3, α^B per W m⁻²). Its Gaussian Chl profiles "
            "for 57 provinces and four seasons come from Longhurst et al. (1995) "
            "and are not in the report. Kulk et al. (2020) describe profiles for the "
            "same 57 provinces and four seasons, so they are probably the same "
            "table. Appendix B of the report gives province values to "
            "check an implementation against.",
        ],
    },
    "model_notebooks/ondrusek01.ipynb": {
        "missing": [
            "The paper's default E_k uses the Waters et al. (1994) E_k/E_PAR "
            "function, whose coefficients are not printed. The depth × time E_k "
            "table (Table 3), which performed as well, is the default here.",
            "The monthly HOT Chl profile parameters are shown only in Fig. 6. The "
            "Gaussian takes user parameters.",
            "Bricaud a_ph and Case-1 Kd replace the 5S and two-stream light code.",
        ],
    },
    "model_notebooks/geostationary/son05.ipynb": {
        "paper": [
            "The paper cites a Table 2 for α^B and P^B_m that is not in the "
            "published PDF. The values were read from the vector paths of Fig. 6, "
            "to about ±0.0005 and ±0.05.",
            "The caption of Fig. 6 says December. The text and axis labels say "
            "September.",
            "The P–E form of Eq. 2 is garbled in the text layer. Its pieces fit the "
            "Smith (1936) function.",
            "The Ahn (2004) Chl band ratio is read from a garbled equation, so its "
            "sign and digits are uncertain.",
        ],
        "missing": [
            "The paper does not say how satellite Chl sets the Gaussian profile. "
            "The default scales it to the surface Chl.",
            "The classifier for well-mixed water (from nLw(670) and modelled "
            "temperature) is unpublished.",
        ],
    },
    "model_notebooks/geostationary/goci_abpm.ipynb": {
        "paper": [
            "The catalogue cites this model as a JGR paper. It is Wu et al. (2022) "
            "in Remote Sens. Environ.",
            "Table 1 gives φ_m = 0.074 for biome 5, while the Results text says "
            "0.10 to 0.125. Table 1 is used.",
            "The equations did not survive text extraction cleanly. Check the "
            "version of record before relying on details.",
        ],
        "missing": [
            "The paper uses the HOPE a_ph shape. The Lee et al. (1998) shape is used "
            "instead.",
            "The curve fitted through sunrise, the GOCI slots and sunset is not "
            "named (PCHIP here), nor is the light level of Zeu (1 % here).",
        ],
    },
    "model_notebooks/geostationary/asaoka20.ipynb": {
        "paper": [
            "The catalogue lists the model as Takano et al. (2020), ECSS 235, "
            "106571. No such paper turns up. The matching paper is Asaoka et al. "
            "(2020), ECSS 244, 106897.",
            "I is given as PAR in \"E m⁻² s⁻¹\", and the accepted manuscript loses "
            "the µ sign elsewhere too. It is read as the mean daytime PAR in µmol "
            "m⁻² s⁻¹, which reproduces the reported range.",
            "Eq. 5 is printed as \"E%(z) = 1 = exp{2.3 (k_sat) z}\". Zeu = "
            "ln(100)/k_sat is used.",
        ],
        "missing": [
            "The GDPS product behind k_sat is not named. Kd(490) or Kd(PAR) are the "
            "candidates.",
        ],
    },
    "model_notebooks/geostationary/kosc_vgpm.ipynb": {
        "missing": [
            "No algorithm document for a KOSC GOCI or GOCI-II production product "
            "could be found. The module implements the recommendation of Yoon et "
            "al. (2012), YSVGPM for gross and Kameda & Ishizaka for net production.",
            "The Siswanto et al. (2006) and Ishizaka et al. (2007) variants are not "
            "included, because their printed forms did not survive text extraction.",
        ],
        "note": [
            "YSVGPM gives very low P^B_opt above its fitting range, so SST is "
            "clipped at 27.2 °C (`clip_sst`).",
            "Weighting the hourly Zeu × Chl by hourly PAR is a choice made here.",
        ],
    },
}


def sidebar_pages():
    """Return the model pages of the sidebar, in order, with their section.

    Returns
    -------
    list of tuple
        ``(section, path)`` for every model notebook listed in ``_quarto.yml``.
    """
    pages, section = [], None
    for line in (ROOT / "_quarto.yml").read_text().splitlines():
        m = re.match(r'\s*- section: "(.*)"', line)
        if m:
            section = m.group(1)
        m = re.match(r"\s*- (model_notebooks/\S+\.ipynb)", line)
        if m and m.group(1) in NOTES:
            pages.append((section, m.group(1)))
    return pages


def title(path):
    """Return the first heading of a notebook.

    Parameters
    ----------
    path : str
        Notebook path relative to the repository root.

    Returns
    -------
    str
        The heading text without the leading hashes.
    """
    nb = json.loads((ROOT / path).read_text())
    for cell in nb["cells"]:
        if cell["cell_type"] == "markdown":
            first = "".join(cell["source"]).splitlines()[0]
            return first.lstrip("# ").strip()
    return path


def bullets(notes, level="###"):
    """Format the notes of one page as markdown.

    Parameters
    ----------
    notes : dict
        Kind to list of notes.
    level : str, optional
        Heading prefix for the kinds. An empty string gives bold labels.

    Returns
    -------
    str
        Markdown text.
    """
    out = []
    for kind, label in KINDS.items():
        if notes.get(kind):
            out.append(f"{level} {label}" if level else f"**{label}**")
            out.append("")
            out += [f"- {cite(n)}" for n in notes[kind]]
            out.append("")
    return "\n".join(out).rstrip() + "\n"


def lines(text):
    """Split text into notebook source lines.

    Parameters
    ----------
    text : str
        Cell source.

    Returns
    -------
    list of str
        Lines that keep their newline characters.
    """
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def update_notebook(path):
    """Replace the Notes cell at the end of a model notebook.

    Parameters
    ----------
    path : str
        Notebook path relative to the repository root.
    """
    file = ROOT / path
    nb = json.loads(file.read_text())
    nb["cells"] = [c for c in nb["cells"]
                   if "notes" not in c.get("metadata", {}).get("tags", [])]
    up = "../" * (path.count("/"))
    text = ("## Notes\n\n" + bullets(NOTES[path], level="")
            + f"\nThe notes of all models are collected on the "
            f"[Notes page]({up}docs/models/notes.qmd).\n")
    cell = {"cell_type": "markdown", "id": "model-notes",
            "metadata": {"tags": ["notes"]}, "source": lines(text)}
    nb["cells"].append(cell)
    file.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")


def write_page(pages):
    """Write ``docs/models/notes.qmd`` with the notes of every model.

    Parameters
    ----------
    pages : list of tuple
        ``(section, path)`` pairs from `sidebar_pages`.
    """
    count = {k: sum(len(NOTES[p].get(k, [])) for _, p in pages) for k in KINDS}
    out = ["---", 'title: "Notes on the models"', "---", "",
           "Each model page ends with a Notes section. This page collects them. "
           "The notes list problems found in the papers and in code, "
           "information that is missing and had to be replaced, and points worth "
           "knowing before using a model. The choices made where information is "
           "missing are described in more detail on each model page and in the "
           "module docstrings.", "",
           "| Kind | Notes |", "|---|---|"]
    out += [f"| {KINDS[k]} | {count[k]} |" for k in KINDS]
    out += ["", "The notes are kept in `docs/scripts/model_notes.py`, which also "
            "writes them into the model pages.", "",
            "::: {.panel-tabset}", "", "## By model", ""]
    section = None
    for sec, path in pages:
        if sec != section:
            out += [f"### {sec}", ""]
            section = sec
        out += [f"#### [{title(path)}](../../{path})", "",
                bullets(NOTES[path], level="#####"), ""]
    out += ["## By kind", ""]
    for kind, label in KINDS.items():
        out += [f"### {label}", ""]
        for _, path in pages:
            for n in NOTES[path].get(kind, []):
                out.append(f"- **[{title(path)}](../../{path}).** {cite(n)}")
        out.append("")
    out += [":::", ""]
    (ROOT / "docs/models/notes.qmd").write_text("\n".join(out))


def main():
    """Update every model notebook and write the collected notes page."""
    pages = sidebar_pages()
    missing = set(NOTES) - {p for _, p in pages}
    if missing:
        raise ValueError(f"notes for pages not in the sidebar: {sorted(missing)}")
    for _, path in pages:
        update_notebook(path)
    write_page(pages)
    print(f"{len(pages)} pages updated, docs/models/notes.qmd written")


if __name__ == "__main__":
    main()
