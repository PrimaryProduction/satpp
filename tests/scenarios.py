"""Model runs used by the regression test.

Every model is run in the three standard scenarios.
"""
import datetime as dt

import numpy as np

from pp_models.astronomy.solar import daylength_hours
from pp_models.chlorophyll.profiles import sinusodal_profile
from pp_models.models import (
    abpm,
    arrigo08,
    arteaga16,
    asanuma,
    asaoka20,
    balch92,
    barnes14,
    belanger13,
    brewin17,
    cafe,
    cbpm,
    cbpm05,
    dierssen00,
    drpp,
    eppley85,
    fox22,
    globcolour,
    goci_abpm,
    hill13,
    hirata09,
    hirawake,
    hoepffner94,
    howard_yoder,
    kahru09,
    kameda05,
    kiefer_mitchell,
    kosc_vgpm,
    ma14,
    marra03,
    morel91,
    morel_berthon89,
    ondrusek01,
    psm,
    smyth05,
    son05,
    tripathy12,
    uitz10,
    vgpm,
    wrm,
    zoffoli18,
)
from pp_models.optics.attenuation import kd490_morel_maritorena2001, kdpar_morel2007
from pp_models.optics.case1 import giop_inputs

# name, lat, yearday, daily PAR (mol m-2 d-1), Chl (mg m-3), SST (C), MLD (m), nitrate
# (uM)
SCENARIOS = [("gyre_summer", 25, 180, 45.0, 0.07, 26.0, 30.0, 0.05),
             ("subpolar_bloom", 50, 150, 40.0, 1.5, 11.0, 20.0, 8.0),
             ("subpolar_winter", 50, 20, 6.0, 0.4, 9.0, 250.0, 12.0)]


def run_all(lat, yd, par, chl, sst, mld, no3):
    iop = giop_inputs(chl)
    kd = float(kd490_morel_maritorena2001(chl))
    DL = daylength_hours(lat, yd)
    dtm = dt.datetime(2020, 1, 1, 12) + dt.timedelta(days=int(yd) - 1)
    hours = goci_abpm.GOCI_HOURS
    pt = goci_abpm.diurnal_par(par, lat, yd, hours)
    out = {
        "psm": psm.daily(sinusodal_profile(chl), dtm, lat, par, 0.03, 4.0,
                         alpha_units="umol")["pp"],
        "cafe": cafe.cafe(par, chl, mld, lat, yd, **iop, sst=sst),
        "abpm": abpm.abpm(par, **iop, lat=lat, yd=yd, sst=sst),
        "wrm": wrm.wrm(par, iop["aph_443"], kd, lat, yd),
        "cbpm2": cbpm.cbpm2(chl, iop["bbp_443"], par, kd, mld, 0.0, DL),
        "cbpm05": cbpm05.cbpm05(chl, iop["bbp_443"], par, kd, mld, lat, yd),
        "morel91": morel91.morel91(par, chl, lat, yd, sst),
        "arrigo08": arrigo08.arrigo08(par, chl, lat, yd, sst, mld),
        "marra03": marra03.marra03(par, chl, sst),
        "vgpm": vgpm.vgpm(par, chl, sst, lat, yd),
        "drpp": drpp.drpp(par, chl, sst, lat, yd),
        "kiefer_mitchell": kiefer_mitchell.kiefer_mitchell(par, chl, kd490=kd,
                                                           full_output=True)["GPP"],
        "uitz10": uitz10.uitz10(par, chl, lat, yd, mld, sst),
        "belanger13": belanger13.belanger13(par, chl, lat, yd, sst=sst),
        "hirawake": hirawake.hirawake(par, iop["aph_443"], lat, yd, kd490=kd),
        "zoffoli18": zoffoli18.zoffoli18(par, **iop, lat=lat, yd=yd, sst=sst),
        "arteaga16": arteaga16.arteaga16(par, chl, sst, no3, mld, kd, lat, yd),
        "hirata09": hirata09.hirata09(iop["aph_443"]),
        "kameda05": kameda05.kameda05(par, chl, sst, lat, yd),
        "ondrusek01": ondrusek01.ondrusek01(par, chl, lat, yd, sst=sst),
        "goci_abpm": goci_abpm.goci_abpm(pt, iop["aph_443"], iop["adg_443"],
                                         iop["bbp_443"], iop["bbp_s"], lat, yd,
                                         sst=sst),
        "son05": son05.son05(par, chl, "MYS", 5, lat, yd, sd=6.0),
        "asaoka20": asaoka20.asaoka20(par, chl, 0.24),
        "ysvgpm": kosc_vgpm.kosc_vgpm(par, chl, sst, lat, yd, sd=6.0),
        "eppley85": eppley85.eppley85(chl),
        "berger89": eppley85.eppley85(chl, version="berger89"),
        "dierssen00": dierssen00.dierssen00(par, chl, lat, yd),
        "howard_yoder": howard_yoder.howard_yoder(par, chl, sst, mld),
        "carr02": howard_yoder.howard_yoder(par, chl, sst, mld, depth="zeu"),
        "balch92": balch92.balch92(chl, sst),
        "hill13": hill13.hill13(chl, kd, mld),
        "globcolour": globcolour.globcolour(par, chl, lat, yd, sst, mld),
        "smyth05": smyth05.smyth05(par, chl, lat, yd, sst),
        "arrigo98": arrigo08.arrigo98(par, chl, lat, yd, sst),
        "kahru09": kahru09.kahru09(par, chl, sst, lat, yd),
        "morel_berthon89": morel_berthon89.morel_berthon89(par, chl),
        "brewin17": brewin17.brewin17(par, chl, lat, yd, mld),
        "curran18": brewin17.curran18(par, chl, lat, yd),
        "barnes14": barnes14.barnes14(par, barnes14.aph665_bricaud(chl),
                                      kdpar_morel2007(kd)),
        "ma14": ma14.ma14(par, iop["aph_443"], kd, 0.0 if no3 >= 0.5 else 100.0),
        "fox22": fox22.fox22(par, chl, mld, lat, yd,
                             iop["bbp_443"] * (443 / 470) ** iop["bbp_s"]),
        "fox20": fox22.fox20(par, chl, mld, lat, yd),
        "asanuma": asanuma.asanuma(par, chl, sst, lat, yd),
        "hoepffner94": hoepffner94.hoepffner94(par, chl, lat, yd),
        "tripathy12": tripathy12.tripathy12(par, chl,
                                            4.6 / kdpar_morel2007(kd)),
    }
    return {k: float(np.asarray(v)) for k, v in out.items()}
