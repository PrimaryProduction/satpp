

import numpy as np
import pandas as pd

from scatter import calc_aw, calc_ay, calc_bbr, calc_bw

phyto_wl = np.array([400, 405, 410, 415, 420, 425, 430, 435, 440, 445, 450, 455, 
                     460, 465, 470, 475, 480, 485, 490, 495, 500, 505, 510, 515,
                     520, 525, 530, 535, 540, 545, 550, 555, 560, 565, 570, 575,
                     580, 585, 590, 595, 600, 605, 610, 615, 620, 625, 630, 635, 
                     640, 645, 650, 655, 660, 665, 670, 675, 680, 685, 690, 695, 
                     700])

def attenuation_dataframe(wavelengths=None):

    wls = phyto_wl if wavelengths is None else wavelengths
    ay  = calc_ay(wls)
    bbr = calc_bbr(wls)
    bw  = calc_bw(wls)
    aw  = calc_aw(wls)
    d_lambda =  np.append(np.diff(wls), np.diff(wls)[-1])
    return pd.DataFrame({"wls":wls, "ay":ay, "bbr":bbr, "bw":bw, "aw":aw,
                         "d_lambda":d_lambda})