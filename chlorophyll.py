
import numpy as np

def sinusodal_profile(depths, sigma, h, B_0, z_m, mixed_layer_only=False, mld=None):

    if mixed_layer_only:
        return _mixed_layer_chlorophyll_profile(depths, B_0, mld)

    chl_profile = np.zeros_like(depths)

    gauss_height = h / (sigma * np.sqrt(2*np.pi))

    # for i in range(len(depth_array)):
    #
    #     c = -0.5 * ( (depth_array[i] - z_m) / sigma ) ** 2
    #     if abs(c) <= 675.:
    #         chl_profile[i] = gauss_height * exp(c) + B_0
    #     else:
    #         chl_profile[i] = 0

    c_arr = -0.5 * ( (depths - z_m) / sigma ) ** 2
    chl_profile = gauss_height * np.exp(c_arr) + B_0

    chl_profile[(abs(c_arr) > 675.)] = 0

    return chl_profile.flatten()

def _mixed_layer_chlorophyll_profile(depths, B_0, mld):
    chl_profile = np.zeros_like(depths)

    for i in range(len(depths)):
        if depths[i] <= mld:
            chl_profile[i] = B_0

    return chl_profile.flatten()