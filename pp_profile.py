
import numpy as np

from absorption import calc_ac

def compute_pp_depth_profile(
        chl_profile: np.ndarray,
        depth_profile: np.ndarray,
        zenith_r: float,
        direct_irradiance: np.ndarray,
        diffuse_irradiance: np.ndarray,
        bw: np.ndarray,
        bbr: np.ndarray,
        ay: np.ndarray,
        province_alpha: float,
        province_pmb: float,
        yellow_substance: float) -> dict:
    
    pp_profile = np.zeros(DEPTH_PROFILE_COUNT)
    par_profile = np.zeros(DEPTH_PROFILE_COUNT)
    euphotic_depth = 0.0
    success = False

    k = np.zeros(WL_COUNT)

    zenith_w = np.arcsin(np.sin(zenith_r) / 1.333)

    i_zero = direct_irradiance + diffuse_irradiance
    mu_d = (direct_irradiance * np.cos(zenith_w) + diffuse_irradiance * 0.831) / i_zero
    i_z = i_zero

    i_alpha_sum = 0.0
    spectral_i_star = 0.0

    ac, ac_mean = calc_ac(chl)
    ac440 = np.interp(wavelengths, ac, 440.0)
    power = -np.log10(chl)
    ay440 = yellow_substance * ac440
    bc660 = 0.407 * chl ** 0.795

    bbtilda = (0.78 + 0.42 * power) * 0.01
    bbtilda[bbtilda < 0.0005] = 0.0005
    bbtilda[bbtilda > 0.01] = 0.01

    a = aw + ac + (ay440[:,np.newaxis] * ay) + 2.0 * bbr
    bc = bc660[:,np.newaxis] * (660.0 / wl_array)**power[:,np.newaxis]
    bc[bc < 0]=0.0
    bb = bc * bbtilda[:,np.newaxis] + bw * 0.50
    K = (a + bb) / mu_d


    for z in range(DEPTH_PROFILE_COUNT):
        chl = chl_profile[z]

        if ac_mean == 0.0:
            if z > 1:
                euph_index = z - 1
                euphotic_depth = depth_profile[euph_index] + DEPTH_PROFILE_STEP * (100.0 * par_profile[euph_index] / par_profile[0]).np.log() / (par_profile[euph_index] / par_profile[z]).np.log()
                success = True
                spectral_i_star = i_alpha_sum / province_pmb
                return {
                    'pp_profile': pp_profile,
                    'par_profile': par_profile,
                    'euphotic_depth': euphotic_depth,
                    'euph_index': euph_index,
                    'spectral_i_star': spectral_i_star,
                    'success': success,
                }

       
            par_profile[z] += i_z[l] * DELTA_LAMBDA

        i_alpha = 0.0
        for l in range(WL_COUNT):
            x = province_alpha * ac[l] * 6022.0 / (2.77 * 36.0 * ac_mean)

            i_alpha += x * DELTA_LAMBDA * i_z[l] / mu_d[l]
            i_z[l] *= np.exp(-k[l] * DEPTH_PROFILE_STEP)

        pp_profile[z] = chl * province_pmb * (1.0 - np.exp(-i_alpha / province_pmb))
        i_alpha_sum += i_alpha

        if z > 0:
            # Additional logic can be added here if needed
            pass

    return {
        'pp_profile': pp_profile,
        'par_profile': par_profile,
        'euphotic_depth': euphotic_depth,
        'success': success,
    }

