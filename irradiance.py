
import numpy as np

class Irradiance:
    
    def __init__(self, zenith_deg, wavelengths_out):
        self.wavelengths_out=wavelengths_out
        self.dir_Ir_output = np.zeros(len(self.wavelengths_out))  # for the interpolated output values
        self.dif_Ir_output = np.zeros(len(self.wavelengths_out))  # for the interpolated values

        zenith_deg = np.minimum(zenith_deg, 79.5)
        self.zenith_deg = zenith_deg
        self.zenith_rad = np.deg2rad(zenith_deg)

    alpha1 = 1.0274
    beta1  = 0.1324
    alpha2 = 1.206
    beta2  = 0.117

    # ozone absorption coefficient
    ao = np.asarray([0., 0., 0., 0., 0., 0.003, 0.006, 0.009, 0.014, 0.021, 0.030, 0.040,
                     0.048, 0.063, 0.075, 0.095, 0.120, 0.119, 0.132, 0.120, 0.065,
                     0.060, 0.028, 0.018])
    # water vapour absorption coefficient
    av = np.asarray([0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
                     0.075, 0., 0., 0., 0., 0.016, 0.0125])
    # Extra terrestrial spectral irradiance
    extspir = np.asarray([1479.1, 1701.3, 1740.4, 1587.2, 1837.0, 2005.0, 2043.0,
                          1987.0, 2027.0, 1896.0, 1909.0, 1927.0, 1831.0, 1891.0,
                          1898.0, 1892.0, 1840.0, 1768.0, 1728.0, 1658.0, 1524.0,
                          1531.0, 1420.0, 1399.0])
    # wavelengths at which to calculate transmittance
    wls = np.asarray(
        [400., 410., 420., 430., 440., 450., 460., 470.,
         480., 490., 500., 510., 520., 530., 540., 550.,
         570., 593., 610., 630., 656., 667.6, 690., 710.]
    )
    wld = wls / 1000.



    # correct factors for diffuse irradiance for 5 wavelengths and 7 zenith angles
    # c = np.asarray([1.11, 1.04, 1.15, 1.12, 1.32,
    #                 1.13, 1.05, 1.00, 0.96, 1.12,
    #                 1.18, 1.09, 1.00, 0.96, 1.07,
    #                 1.24, 1.11, 0.99, 0.94, 1.02,
    #                 1.46, 1.24, 1.06, 0.99, 1.10,
    #                 1.70, 1.34, 1.07, 0.96, 0.90,
    #                 2.61, 1.72, 1.22, 1.04, 0.80])

    # because python uses row-major indexing, I have manually transposed this and made it into a 2d array
    c = np.asarray(
        [
            [1.11, 1.13, 1.18, 1.24, 1.46, 1.70, 2.61],
            [1.04, 1.05, 1.09, 1.11, 1.24, 1.34, 1.72],
            [1.15, 1.00, 1.00, 0.99, 1.06, 1.07, 1.22],
            [1.12, 0.96, 0.96, 0.94, 0.99, 0.96, 1.04],
            [1.32, 1.12, 1.07, 1.02, 1.10, 0.90, 0.80]
        ]
    )

    cd = np.asarray([0., 37., 48.19, 60., 70., 75., 80.])

    # will be interpolated from c1 for all 61 wavelengths
    c1 = None
    c2 = None

    dif_Ir = None  # Diffuse Irradiance



    ro_S = None  # albedo of air



    @property
    def airmass(self):

        airmass = 1.0 / (np.cos(self.zenith_rad) + 
                              0.15 * (93.885 - self.zenith_deg) ** (-1.253))
        if hasattr(airmass, "ndim"):
            airmass = np.maximum(airmass, 1)
        else:
            if airmass < 1: airmass = 1
        return airmass

    @property
    def rayleigh_transmittance(self):
        if hasattr(self.airmass, "ndim"):
            airmass = self.airmass[...,None]
        else:
            airmass = self.airmass
        return np.exp(-airmass / (self.wld**4 * (115.6406 - 1.335 / self.wld**2)))
    @property
    def tr(self):
        return self.rayleigh_transmittance

    @property
    def aerosol_transmittance(self):
        wld = self.wld
        if hasattr(self.tr, "ndim"):
            tr = self.tr[...,None]
        else:
            tr = self.tr
        if hasattr(self.airmass, "ndim"):
            airmass = self.airmass[...,None]
        else:
            airmass = self.airmass
        # AEROSOL SCATTERING AND ABSORBTION
        ta = np.zeros_like(self.tr)
        ta[..., 0:10] = np.exp(-self.beta1 * wld[0:10] ** (-self.alpha1) * airmass)
        ta[..., 10:]  = np.exp(-self.beta2 * wld[10:]  ** (-self.alpha2) * airmass)
        return ta
    @property
    def ta(self):
        return self.aerosol_transmittance

    @property
    def water_vapour_transmittance(self):
        # WATER VAPOUR ABSORPTION
        w = 2.
        # av = water vapour absorption coefficient
        av = self.av
        if hasattr(self.airmass, "ndim"):
            airmass = self.airmass[...,None]
        else:
            airmass = self.airmass
        return np.exp(-0.3285 * av * (w + (1.42 - w) * 0.5) * 
                         airmass / (1. + 20.07 * av * airmass) ** 0.45)
    @property
    def tw(self):
        return self.water_vapour_transmittance

    @property
    def ozone_transmittance(self):
        zenith = self.zenith_rad
        airmass = self.airmass
        ao  = self.ao
        em0 = 35. / ((1224. * (np.cos(zenith)) ** 2. + 1.) ** 0.5)
        if hasattr(em0, "ndim"):
            em0 = em0[...,None]
        # old model values
        # self.to = exp(-ao * 0.344 * em0)
        # self.tu = exp(-1.41 * 0.15 * airmass / (1. + 118.3 * 0.15 * airmass) ** 0.45)
        # to be corrected to these values once I have tested equivalency with current codebase
        return np.exp(-ao * 0.344 * em0)
    @property
    def to(self):
        return self.ozone_transmittance
    @property
    def tu(self):
        return np.exp(-1.41 * 0.3 * self.airmass / (1. + 118.3 * 0.3 * self.airmass) ** 0.45)

    @property
    def air_albedo(self):
        ro_S = self.to * self.tw * (self.ta * (1. - self.tr) * 0.5 + self.tr * (1 - self.ta) * 0.22 * 0.928)
        if ro_S.ndim >1:
            ro_S[...,23] *= self.tu
        else:
            ro_S[23] *= self.tu
        return ro_S
    @property
    def ro_S(self):
        return self.air_albedo

    @property
    def direct_irradiance(self):
        dir_Ir = self.extspir * self.tr * self.ta * self.tw * self.to
        if dir_Ir.ndim >1:
            dir_Ir[...,23] *= self.tu
        else:
            dir_Ir[23] *= self.tu
        return dir_Ir
    @property
    def dir_Ir(self):
        return self.direct_irradiance

    def compute_diffuse_irradiance(self):
        zenith_deg = self.zenith_deg
        cd = self.cd
        c = self.c

        if hasattr(self.zenith_deg, "ndim"):
            d_deg = self.cd - self.zenith_deg[...,None]
        else:
            d_deg = self.cd - self.zenith_deg

        # Calculate the interpolated c 
        cd_idx   = np.argmin(np.abs(d_deg), axis=-1)
        zdiff    = zenith_deg - self.cd[cd_idx]
        cd_idx2  = (cd_idx + zdiff/abs(zdiff)).astype(int)
        frac     = abs(zdiff) / (self.cd[cd_idx2] - self.cd[cd_idx])
        c_blend  = self.c[:,cd_idx2]*frac + self.c[:,cd_idx]*(1-frac)

        #print('INTERNAL WLS SHAPE: ', self.wls.shape)
        # compute for the 5 major corrected wavelengths
        self.c1 = np.zeros(5)
        self.c2 = np.zeros_like(self.wls)
        for i in range(5):
            self.c1[i] = (c[i, cd_idx] - c[i, cd_idx - 1]) * frac + c[i, cd_idx - 1]

        # now begin interpolating for all 61 wavelengths
        self.c2[0] = self.c1[0]
        
        c1 = self.c1
        l = 0
        for l1 in range(1, 4):
            cinc = (c1[l1 - 1] - c1[l1]) / 5.
            for l2 in range(0, 5):
                l += 1
                self.c2[l] = self.c2[l - 1] - cinc

        cdif = self.c1[4] - self.c1[3]
        wldif = 710. - 550.

        for l1 in range(16, 24):
            wlinc = (self.wls[l1] - self.wls[l1 - 1]) / wldif
            cinc = cdif * wlinc
            l += 1
            self.c2[l] = self.c2[l - 1] + cinc

        c2 = self.c2
        extspir = self.extspir
        zenith_rad = self.zenith_rad

        xx = extspir * np.cos(zenith_rad) * self.to * self.tw
        r = xx * self.ta * (1. - self.tr) * 0.5
        a = xx * self.tr * (1. - self.ta) * 0.928 * 0.82

        r[22] *= self.tu
        a[22] *= self.tu

        dir_Ir = self.dir_Ir
        ro_S = self.ro_S

        g = (dir_Ir * np.cos(zenith_rad) + (r + a) * c2) * ro_S * 0.05 / (1. - 0.05 * ro_S)
        self.dif_Ir = (r + a) * c2 + g


    def interpolate_irradiances(self):

        # first element (400nm) is correct
        self.dir_Ir_output[0] = self.dir_Ir[0]
        self.dif_Ir_output[0] = self.dif_Ir[0]

        self.dir_Ir_output=np.interp(self.wavelengths_out, self.wls, self.dir_Ir)
        self.dif_Ir_output=np.interp(self.wavelengths_out, self.wls, self.dif_Ir)
        #print(self.dir_Ir_output.shape)

    def computeBirdDirectDiffuse(self, flagb=False):

        if flagb is True:
            self.compute_airmass()
        else:
            self.airmass = 1.90


        self.compute_ozone_transmittance()

        if flagb is False:
            self.compute_air_albedo()
            # now that we have an initial estimate of air albedo, lets recalculate with new airmass
            self.computeBirdDirectDiffuse(flagb=True)

        self.compute_diffuse_irradiance()

        # self.interpolate_irradiances()
        self.interpolate_irradiances()

        return {'direct': self.dir_Ir_output, 'diffuse': self.dif_Ir_output}


