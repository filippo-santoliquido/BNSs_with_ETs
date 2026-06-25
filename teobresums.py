"""Notes on TEOBResumS installation:

- Clone the repository from https://git.ligo.org/waveforms/software/teobresums/
- Checkout the branch LVK-Dali
- Within the Python folder, run pip install .

"""

import warnings
from typing import Optional

try:
    import EOBRun_module
except ImportError as e:
    warnings.warn("The TEOBResumS package has failed to load")

import bilby
import numpy as np

import math
import numpy as np
from typing import Callable, NamedTuple

AMP_SI_BASE: float = 4.2425873413901263e24
# Mpc / Msun**2 / Hz


class Mode(NamedTuple):
    r"""A single :math:`(\ell, m)` mode of the spherical-harmonic decomposition.

    Used throughout the codebase as a hashable identifier for the modes
    that the surrogate supports (e.g. as keys in
    :data:`_post_newtonian_amplitudes_by_mode`).

    Attributes
    ----------
    l : int
        Polar index :math:`\ell`.
    m : int
        Azimuthal index :math:`m`. Positive for the modes physically
        stored; the negative-:math:`m` counterpart is obtained via
        :meth:`opposite`.
    """

    l: int
    m: int

    def opposite(self) -> "Mode":
        r"""Return the mode :math:`(\ell, -m)`.

        The negative-:math:`m` modes are not stored independently; they
        are reconstructed from the positive-:math:`m` ones using the
        standard parity relation
        :math:`h_{\ell,-m} = (-1)^\ell\, h_{\ell m}^*`.
        """
        return self.__class__(self.l, -self.m)


def factorial(n):
    return math.factorial(n)

def wigner_d_function(l, m, s, i):
    """
    Compute the Wigner d-function d^l_{m,s}(i) as described in (II.8) of 
    https://arxiv.org/pdf/0709.0093.pdf.

    Parameters:
    l (int): upper index
    m (int): first lower index
    s (int): second lower index
    i (float): argument of the Wigner d-function (angle in radians)

    Returns:
    float: The value of the Wigner d-function d^l_{m,s}(i)
    """
    
    # Compute half-angle cos and sin for the given input
    costheta = math.cos(i * 0.5)
    sintheta = math.sin(i * 0.5)
    
    # Normalization factor: sqrt( (l+m)! * (l-m)! * (l+s)! * (l-s)! )
    norm = math.sqrt(factorial(l + m) * factorial(l - m) * factorial(l + s) * factorial(l - s))
    
    # Set the bounds for summation: ki and kf are the range of summation indices
    ki = max(0, m - s)
    kf = min(l + m, l - s)
    
    # Initialize the Wigner d-function value
    dWig = 0.0
    
    # Loop over k from ki to kf, summing the terms of the series
    for k in range(ki, kf + 1):
        # Compute the current term of the summation
        div = 1.0 / (factorial(k) * factorial(l + m - k) * factorial(l - s - k) * factorial(s - m + k))
        
        # Accumulate the terms: (-1)^k * (cos(theta))^(2l+m-s-2k) * (sin(theta))^(2k+s-m)
        dWig += div * (pow(-1, k) * pow(costheta, 2 * l + m - s - 2 * k) * pow(sintheta, 2 * k + s - m))
    
    # Return the final value: norm * sum of the series
    return norm * dWig

def spinsphericalharm(s, l, m, phi, i):
    """
    Compute the spin-weighted spherical harmonics Y_{lm}^s(phi, i).
    
    Parameters:
    s (int): Spin weight
    l (int): Multipolar index l
    m (int): Multipolar index m
    phi (float): Azimuthal angle (radians)
    i (float): Polar angle (radians)
    
    Returns:
    tuple: (rY, iY) where rY is the real part and iY is the imaginary part of the spin-weighted spherical harmonic
    """
    
    # Check for valid (l, m) values
    if l < 0 or m < -l or m > l:
        raise ValueError("Invalid (l,m) values in spinsphericalharm")
    
    # Compute the normalization constant c
    c = (-1.0)**(-s) * math.sqrt((2.0 * l + 1.0) / (4.0 * math.pi))
    
    # Compute the Wigner d-function value
    dWigner = c * wigner_d_function(l, m, -s, i)
    
    # Compute the real part of the spin-weighted spherical harmonic
    rY = math.cos(m * phi) * dWigner
    
    # Compute the imaginary part of the spin-weighted spherical harmonic
    iY = math.sin(m * phi) * dWigner
    
    # Return the real and imaginary parts
    return rY, iY


def _compute_Ylm_modes(
    modes: list[Mode],
    phi: float,
    iota: float,
) -> tuple[
    dict[Mode, float],
    dict[Mode, float],
    dict[Mode, float],
    dict[Mode, float],
]:
    r"""Evaluate the spin-weighted spherical harmonics for the given modes.

    For each mode :math:`(\ell, m)`, computes both
    :math:`{}_{-2}Y_{\ell m}(\iota, \varphi)` and the "opposite"
    :math:`{}_{-2}Y_{\ell,-m}(\iota, \varphi)`, splitting them into
    real and imaginary parts. These are the building blocks consumed
    by :func:`_build_mode_coeffs`.

    Parameters
    ----------
    modes : list[Mode]
        Modes for which to evaluate the harmonics.
    phi : float
        Azimuthal angle :math:`\varphi`, in radians.
    iota : float
        Polar (inclination) angle :math:`\iota`, in radians.

    Returns
    -------
    tuple[dict, dict, dict, dict]
        Four dictionaries, in order:

        * ``Ylm_real[(l, m)]`` and ``Ylm_imag[(l, m)]`` are the real
            and imaginary parts of :math:`{}_{-2}Y_{\ell m}`,
        * ``Ylm_real_mneg[(l, -m)]`` and ``Ylm_imag_mneg[(l, -m)]``
            are the same quantities for the opposite mode
            :math:`{}_{-2}Y_{\ell,-m}`, keyed by ``mode.opposite()``.
    """
    Ylm_real: dict[Mode, float] = {}
    Ylm_imag: dict[Mode, float] = {}
    Ylm_real_mneg: dict[Mode, float] = {}
    Ylm_imag_mneg: dict[Mode, float] = {}

    for mode in modes:
        Ylm_real[mode], Ylm_imag[mode] = spinsphericalharm(
            -2, mode.l, mode.m, phi, iota
        )
        mode_opposite = mode.opposite()
        Ylm_real_mneg[mode_opposite], Ylm_imag_mneg[mode_opposite] = spinsphericalharm(
            -2, mode.l, -mode.m, phi, iota
        )

    return Ylm_real, Ylm_imag, Ylm_real_mneg, Ylm_imag_mneg

# @njit(parallel=True, fastmath=True)
def hp_hc_one_mode(
    amp: np.ndarray,
    cosphi: np.ndarray,
    sinphi: np.ndarray,
    coeffs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""Sum the per-mode contributions into the two polarizations.
    From mlgw_bns_HOM.
    """


    h_plus_real = amp * (
        cosphi * coeffs[0] + sinphi * coeffs[1]
    )
    h_plus_imag = amp * (
        cosphi * coeffs[2] + sinphi * coeffs[3]
    )
    h_cross_real = amp * (
        cosphi * coeffs[4] + sinphi * coeffs[5]
    )
    h_cross_imag = amp * (
        cosphi * coeffs[6] + sinphi * coeffs[7]
    )

    return h_plus_real, h_plus_imag, h_cross_real, h_cross_imag

def build_mode_coeffs(
    mode: Mode,
    phi: float,
    iota: float,
) -> np.ndarray:
    r"""Build the spherical-harmonic coefficients required by the mode sum.

    For each requested mode :math:`(\ell, m)`, this function combines
    :math:`{}_{-2}Y_{\ell m}` and :math:`{}_{-2}Y_{\ell,-m}` according to
    the standard symmetry relation between positive and negative
    azimuthal modes (whose sign depends on the parity of :math:`\ell`),
    so that the contribution to :math:`h_+` and :math:`h_\times` can be
    written as a real linear combination of
    :math:`\cos\phi_{\ell m}` and :math:`\sin\phi_{\ell m}`.
    """

    coeffs = np.zeros((8))

    mode_opp = mode.opposite()
    
    yr, yi = spinsphericalharm(
                -2, mode.l, mode.m, phi, iota
            )
    yr_m, yi_m = spinsphericalharm(
                -2, mode.l, -mode.m, phi, iota
            )

    if mode.l % 2:
        # Odd l: Y_{l,-m} = -conj(Y_{l,m}) under the symmetry assumed here.
        coeffs[0] = yr - yr_m
        coeffs[1] = -(yi + yi_m)
        coeffs[2] = yi + yi_m
        coeffs[3] = yr - yr_m
        coeffs[4] = -(yi - yi_m)
        coeffs[5] = -(yr + yr_m)
        coeffs[6] = yr + yr_m
        coeffs[7] = -(yi - yi_m)
    else:
        # Even l: Y_{l,-m} = +conj(Y_{l,m}).
        coeffs[0] = yr + yr_m
        coeffs[1] = -(yi - yi_m)
        coeffs[2] = yi - yi_m
        coeffs[3] = yr + yr_m
        coeffs[4] = -(yi + yi_m)
        coeffs[5] = -(yr - yr_m)
        coeffs[6] = yr - yr_m
        coeffs[7] = -(yi + yi_m)
    return coeffs


def modes_to_k(modes):
    """TEOBResumS-specific function for converting
    a list of modes expressed as (l, m) into a list of single
    integers k.

    Call signature: list[tuple[int, int]] -> list[int]
    """
    return [int(x[0] * (x[0] - 1) / 2 + x[1] - 2) for x in modes]

def compute_symmetric_mass_ratio(parameter_dict):
    m1, m2 = parameter_dict["mass1"], parameter_dict["mass2"]

    return m1 * m2 / (m1 + m2) ** 2

def convert_to_teob_params(params):
    q = params["mass_ratio"]
    eta = q / (1 + q) ** 2
    total_mass = params["chirp_mass"] / eta ** (3 / 5)
    m1 = total_mass * q / (1 + q)

    # clipping to prevent rounding errors when q=1
    m2 = np.clip(total_mass / (1 + q), 0, m1)

    srate = params.get('srate')
    mode_array = params.get('mode_array')
    initial_frequency = params.get('initial_frequency')

    # set TEOB dict
    params_teob = { 'M':                    total_mass,
                    'q':                    params['mass_ratio'],
                    'chi1':                 params['chi_1'],
                    'chi2':                 params['chi_2'],
                    'chi1z':                params['chi_1'],
                    'chi2z':                params['chi_2'],
                    'LambdaAl2':            params['lambda_1'],
                    'LambdaBl2':            params['lambda_2'],
                    'distance':             params['luminosity_distance'],
                    'inclination':          params['theta_jn'],
                    'coalescence_angle':    params['phase'],
                    'srate':                srate,
                    'srate_interp':         srate,
                    'use_geometric_units':  "no",
                    'output_hpc':           "no",
                    'output_multipoles':    "no",
                    'use_mode_lm':          modes_to_k(mode_array),
                    'domain':               1,
                    'interp_freqs':         "yes",
                    # 'freqs':                freqs.tolist(),
                    'reference_frequency':    params.get("reference_frequency", initial_frequency),
                    'initial_frequency':     initial_frequency,
                    }
    

    if params.get('eccentricity', 0.) != 0:
        params_teob['ecc'] = params['eccentricity']

    if params.get('s1x', 0.) != 0:
        params_teob['chi1x'] = params['s1x']
    if params.get('s1y', 0.) != 0:
        params_teob['chi1y'] = params['s1y']
    if params.get('s2x', 0.) != 0:
        params_teob['chi2x'] = params['s2x']
    if params.get('s2y', 0.) != 0:
        params_teob['chi2y'] = params['s2y']

    try:
        check = params_teob['chi1x']**2+params_teob['chi1y']**2+params_teob['chi2x']**2+params_teob['chi2y']**2
        if check > 1e-7:
            params_teob['use_spins'] = 2
    except KeyError:
        pass

    added_keys = list(params_teob.keys())

    return params_teob | params, added_keys

def teobresums_spa_bilby_wrapper(freqs, 
                                 M, q, 
                                 chi1z, chi2z, 
                                 LambdaAl2, LambdaBl2, 
                                 distance, inclination, 
                                 coalescence_angle, 
                                 srate, use_mode_lm, initial_frequency, **kwargs):

    params_teob = { 'M':                    M,
                    'q':                    q,
                    'chi1':                 chi1z,
                    'chi2':                 chi2z,
                    'chi1z':                chi1z,
                    'chi2z':                chi2z,
                    'LambdaAl2':            LambdaAl2,
                    'LambdaBl2':            LambdaBl2,
                    'distance':             distance,
                    'inclination':          inclination,
                    'coalescence_angle':    coalescence_angle,
                    'srate':                srate,
                    'srate_interp':         srate,
                    'use_geometric_units':  "no",
                    'output_hpc':           "no",
                    'output_lm':            use_mode_lm,
                    'output_multipoles':    "yes",
                    'use_mode_lm':          use_mode_lm,
                    'domain':               1,
                    'interp_freqs':         "yes",
                    'freqs':                freqs.tolist(),
                    'initial_frequency':    initial_frequency,
                    'arg_out': "yes",
    }
    
    eta = q / (1 + q) ** 2

    mode_array = kwargs.get('mode_array')

    f, re_hp, im_hp, re_hc, im_hc, hflm, htlm, dyn = EOBRun_module.EOBRunPy(params_teob)
    hp_eob, hc_eob   = re_hp-1j*im_hp, re_hc-1j*im_hc
    
    ret = {}
        
    for mode, k in zip(mode_array, use_mode_lm):
        
        amp =  hflm[str(k)][0]
        cosphi, sinphi = np.cos(hflm[str(k)][1]), np.sin(hflm[str(k)][1])
        
        coeffs = build_mode_coeffs(Mode(*mode), coalescence_angle, inclination)
        
        h_plus_real, h_plus_imag, h_cross_real, h_cross_imag = hp_hc_one_mode(amp, cosphi, sinphi, coeffs)
        
        pre =  M**2 * eta / distance / AMP_SI_BASE / 2.
        ret[f'{mode[0],mode[1]}'] = {}
        ret[f'{mode[0],mode[1]}']['plus'] = (h_plus_real + 1j*h_plus_imag ) * pre
        ret[f'{mode[0],mode[1]}']['cross'] = (h_cross_real + 1j*h_cross_imag) * pre
        
    # NEED TO OUTPUT A DICTIONARY IN THE FORM
    # res['l,m']['plus'/'cross] = FD WAVEFORM

    # plus_est = np.zeros_like(hp_eob)
    # cross_est = np.zeros_like(hp_eob)
    # for key in ret:
    #     plus_est += ret[key]['plus']
    #     cross_est += ret[key]['cross']

    # plt.semilogx(freqs, abs(plus_est), label='Total $|h_+|$ Reconstructed')
    # plt.semilogx(freqs, abs(hp_eob), label='Total $|h_+|$ from TEOB', ls='--')

    # plt.semilogx(freqs, abs(cross_est), label='Total $|h_\\times|$ Reconstructed')
    # plt.semilogx(freqs, abs(hc_eob), label='Total $|h_\\times|$ from TEOB', ls='--')

    # plt.legend()
    # plt.show()
    # plt.close()

    return ret

def nrpmw_wrapper_bilby(freqs, params):
    from bajes.obs.gw.approx.nrpmw import nrpmw_attach_wrapper


    params_nrpmw = {
        'mtot': total_mass,
        'q':                    params['mass_ratio'],
        's1z':                 params['chi_1'],
        's2z':                 params['chi_2'],
        'lambda1':            params['lambda_1'],
        'lambda2':            params['lambda_2'],
        'distance':             params['luminosity_distance'],
        'inclination':          params['theta_jn'],
        'cos_iota':          np.cos(params['theta_jn']),
        'phi_ref':    params['phase'],
        'srate':                srate,
        'initial_frequency':    f_min,
        'seglen': 100.,
        'NRPMw_t_coll': 0.005,
    }

    # compute EOB waveform
    f, re_hp, im_hp, re_hc, im_hc = EOBRun_module.EOBRunPy(params_teob)
    hp_eob, hc_eob   = teobresums_spa_bilby_wrapper(freqs, **params)
    # compute PM waveform
    hp_pm, hc_pm = nrpmw_attach_wrapper(freqs, params_nrpmw)
    
    # return hp_eob+hp_pm , hc_eob+hc_pm
    return hp_pm , hc_pm

if __name__ == '__main__':
    
    from bilby.gw.prior import PriorDict
    import matplotlib.pyplot as plt 
    
    priors = PriorDict({
        'mass_ratio': bilby.gw.prior.UniformInComponentsMassRatio(minimum=0.5, maximum=1, name='mass_ratio', latex_label='$q$', unit=None, boundary=None, equal_mass=False), 
        'chirp_mass': bilby.gw.prior.UniformInComponentsChirpMass(minimum=1, maximum=1.3, name='chirp_mass', latex_label='$\\mathcal{M}$', unit=None, boundary=None), 
        'dec': bilby.core.prior.Cosine(minimum=-np.pi/2., maximum=np.pi/2., name='dec', latex_label='$\\mathrm{DEC}$', unit=None, boundary=None), 
        'ra': bilby.core.prior.Uniform(minimum=0., maximum=2*np.pi, name='ra', latex_label='$\\mathrm{RA}$'),
        'luminosity_distance': bilby.gw.prior.UniformSourceFrame(minimum=5.0, maximum=100.0, cosmology='Planck15', name='luminosity_distance', latex_label='$d_L$', unit='Mpc', boundary=None), 
        'theta_jn': bilby.core.prior.Sine(minimum=0, maximum=3.141592653589793, name='theta_jn', latex_label='$\\theta_{JN}$', unit=None, boundary=None),
        'psi': bilby.core.prior.Uniform(minimum=0, maximum=3.141592653589793, name='psi', latex_label='$\\psi$', unit=None, boundary='periodic'), 
        'phase': bilby.core.prior.Uniform(minimum=0, maximum=6.283185307179586, name='phase', latex_label='$\\phi$', unit=None, boundary='periodic'), 
        'chi_1':  bilby.gw.prior.AlignedSpin(
            a_prior=bilby.gw.prior.Uniform(minimum=0, maximum=0.9, name=None, latex_label=None, unit=None, boundary=None), 
            z_prior=bilby.gw.prior.Uniform(minimum=-1, maximum=1, name=None, latex_label=None, unit=None, boundary=None), 
            name='chi_1', latex_label='$\\chi_1$', unit=None, boundary=None, minimum=-0.9, maximum=0.9), 
        'chi_2': bilby.gw.prior.AlignedSpin(
            a_prior=bilby.gw.prior.Uniform(minimum=0, maximum=0.9, name=None, latex_label=None, unit=None, boundary=None), 
            z_prior=bilby.gw.prior.Uniform(minimum=-1, maximum=1, name=None, latex_label=None, unit=None, boundary=None), 
            name='chi_2', latex_label='$\\chi_2$', unit=None, boundary=None, minimum=-0.9, maximum=0.9), 
        'lambda_1': bilby.core.prior.Uniform(minimum=0, maximum=2000, name='lambda_1', latex_label='$\\lambda_1$', unit=None, boundary=None), 
        'lambda_2': bilby.core.prior.Uniform(minimum=0, maximum=2000, name='lambda_1', latex_label='$\\lambda_2$', unit=None, boundary=None), 
        'geocent_time': bilby.core.prior.Uniform(minimum=-2, maximum=+2, name='geocent_time', latex_label='$t_c$', unit='s', boundary=None),
    })

    
    minimum_frequency = 20
    maximum_frequency = 4096
    sampling_frequency = maximum_frequency * 2
    reference_frequency = 20
    waveform_approximant = 'TEOBResumSPA'
    mode_array = [
        [2,2], 
        [2,1], [3,2],[3,3],[4,4]
        ]


    freqs = np.geomspace(20, 4000, num=20000)
    np.random.seed(141)
    params = priors.sample() | {
        'mode_array': mode_array,
        'initial_frequency': freqs[0],
        'srate': sampling_frequency,
        }
    
    
    res = teobresums_spa_bilby_wrapper(
        freqs, **(convert_to_teob_params(params)[0])
    )
    
    # plt.plot(freqs, abs(res['plus']),label='teob hp')
    # plt.plot(freqs, abs(res['cross']), label='teob hp')

    # to adapt

    litle_extra_time = 10
    duration = bilby.gw.detector.get_safe_signal_duration(mass_1 = 1.4, 
                                                          mass_2 = 1.4, 
                                                          a_1 = 0.,
                                                          a_2 = 0., 
                                                          tilt_1 = 0., 
                                                          tilt_2 =0., 
                                                          flow=minimum_frequency) + litle_extra_time
    # logger.info(f"Source duration = {duration} s + {litle_extra_time} s")
    
    # for key in ['total_mass', 'mass_1', 'mass_1_source', 'mass_2', 'mass_2_source']:
    #     injection_parameters.pop(key, None)
    
    start_time = 0.
    
    waveform_generator = bilby.gw.WaveformGenerator(
        duration=duration, 
        sampling_frequency=sampling_frequency,
        frequency_domain_source_model=teobresums_spa_bilby_wrapper,
        parameter_conversion=convert_to_teob_params,
        waveform_arguments=dict(waveform_approximant='waveform_approximant',
                                reference_frequency=reference_frequency,
                                minimum_frequency=minimum_frequency,
                                mode_array=mode_array))
    
    strain = waveform_generator.frequency_domain_strain(params)
    # plt.plot(waveform_generator.frequency_array, abs(strain['plus']), label='bilby hp')
    # plt.plot(waveform_generator.frequency_array, abs(strain['cross']), label='bilby hc')
    
    # plt.legend()
    
    # plt.show()
    