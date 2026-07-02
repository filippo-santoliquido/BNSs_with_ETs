"""TEOBRESUMS Installation

- Clone the repo from https://bitbucket.org/teobresums/teobresums/src/GIOTTO/

(the GIOTTO branch is OK),
(in a folder on the same level as `BNSs_with_ETs`)

- go to the teobresums/Python branch
- source the venv you use for PE (important to avoid numpy version issues)
- compile, with

$ make

Then you're good to go!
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
    l: int
    m: int

    def opposite(self) -> "Mode":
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


def hp_hc_one_mode(
    amp, 
    phi,
    mode,
    reference_phase,
    inclination,
    ):
    
    Y_real, Y_imag = spinsphericalharm(
            -2, mode.l, mode.m, reference_phase, inclination,
            )
    Y_real_mneg, Y_imag_mneg = spinsphericalharm(
                -2, mode.l, -mode.m, reference_phase, inclination,
            )

    cosPhi = np.cos(phi)
    sinPhi = np.sin(phi)
    cosPhipm = np.cos(phi + np.pi/2.)
    sinPhipm = np.sin(phi + np.pi/2.)
    
    # reference C code, from 
    #   /* H_{l-m} = (-)^l H^{*}_{lm} */
    #   if (LINDEX[k] % 2) {
    #     sumpr +=  Aki * (cosPhi*(Y_real[k] - Y_real_mneg[k]) - sinPhi* (Y_imag[k] + Y_imag_mneg[k]));
    #     sumpi +=  Aki * (cosPhi*(Y_imag[k] + Y_imag_mneg[k]) + sinPhi* (Y_real[k] - Y_real_mneg[k]));
    #     sumcr +=  Aki * (cosPhipm* (Y_real[k] + Y_real_mneg[k]) - sinPhipm* (Y_imag[k] - Y_imag_mneg[k]));
    #     sumci +=  Aki * (cosPhipm* (Y_imag[k] - Y_imag_mneg[k]) + sinPhipm* (Y_real[k] + Y_real_mneg[k]));
    #   } else {
    #     sumpr +=  Aki * (cosPhi* (Y_real[k] + Y_real_mneg[k]) - sinPhi* (Y_imag[k] - Y_imag_mneg[k]));
    #     sumpi +=  Aki * (cosPhi* (Y_imag[k] - Y_imag_mneg[k]) + sinPhi* (Y_real[k] + Y_real_mneg[k]));
    #     sumcr +=  Aki * (cosPhipm* (Y_real[k] - Y_real_mneg[k]) - sinPhipm* (Y_imag[k] + Y_imag_mneg[k]));
    #     sumci +=  Aki * (cosPhipm* (Y_imag[k] + Y_imag_mneg[k]) + sinPhipm* (Y_real[k] - Y_real_mneg[k]));
    #   }    #   

    if mode.l % 2 == 1:
        pr =  amp * (cosPhi*(Y_real - Y_real_mneg) - sinPhi* (Y_imag + Y_imag_mneg))
        pi =  amp * (cosPhi*(Y_imag + Y_imag_mneg) + sinPhi* (Y_real - Y_real_mneg))
        cr =  amp * (cosPhipm* (Y_real + Y_real_mneg) - sinPhipm* (Y_imag - Y_imag_mneg))
        ci =  amp * (cosPhipm* (Y_imag - Y_imag_mneg) + sinPhipm* (Y_real + Y_real_mneg))
    else:
        pr =  amp * (cosPhi* (Y_real + Y_real_mneg) - sinPhi* (Y_imag - Y_imag_mneg))
        pi =  amp * (cosPhi* (Y_imag - Y_imag_mneg) + sinPhi* (Y_real + Y_real_mneg))
        cr =  amp * (cosPhipm* (Y_real - Y_real_mneg) - sinPhipm* (Y_imag + Y_imag_mneg))
        ci =  amp * (cosPhipm* (Y_imag + Y_imag_mneg) + sinPhipm* (Y_real - Y_real_mneg))

    if mode.m % 2 == 0:
        return pr - 1j * pi, cr - 1j * ci
    else:
        return -(pr - 1j * pi), -(cr - 1j * ci)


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

    # set TEOB dict
    params_teob = { 'M':                    total_mass,
                    'q':                    params['mass_ratio'],
                    'mass_1':               m1,
                    'mass_2':               m2,
                    'chi1':                 params['chi_1'],
                    'chi2':                 params['chi_2'],
                    'chi1z':                params['chi_1'],
                    'chi2z':                params['chi_2'],
                    'LambdaAl2':            params['lambda_1'],
                    'LambdaBl2':            params['lambda_2'],
                    'distance':             params['luminosity_distance'],
                    'inclination':          params['theta_jn'],
                    'coalescence_angle':    params['phase'],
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
                                 **kwargs):

    if 'frequency_bin_edges' in kwargs:
        freqs = kwargs['frequency_bin_edges'].tolist()
    else:
        freqs = freqs.tolist()
    
    waveform_kwargs = dict(
        waveform_approximant="TEOBResumSPA",
        reference_frequency=20.,
        minimum_frequency=20.0,
        maximum_frequency=freqs[-1],
        catch_waveform_errors=False,
        mode_array=[[2,2],[3,2],[3,3],[4,4]],
        pn_amplitude_order=0,
    )

    waveform_kwargs.update(kwargs)

    use_mode_lm = modes_to_k(waveform_kwargs['mode_array'])
    
    max_m = 0
    for l, m in waveform_kwargs['mode_array']:
        if m>max_m:
            max_m = m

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
                    'srate':                waveform_kwargs['maximum_frequency']*2,
                    'srate_interp':         waveform_kwargs['maximum_frequency']*2,
                    'use_geometric_units':  "no",
                    'output_hpc':           "no",
                    'output_lm':            use_mode_lm,
                    'output_multipoles':    "no",
                    'use_mode_lm':          use_mode_lm,
                    'domain':               1,
                    'interp_freqs':         "yes",
                    'freqs':                freqs,
                    'output_dir':           "data",
                    'initial_frequency':    waveform_kwargs['minimum_frequency'] / max_m,
                    'reference_frequency':  waveform_kwargs["reference_frequency"],
                    'arg_out':              "yes",
                    # "time_shift_FD":        "no",               
    }

    
    eta = q / (1 + q) ** 2

    mode_array = kwargs.get('mode_array')

    f, re_hp, im_hp, re_hc, im_hc, hflm, htlm, dyn = EOBRun_module.EOBRunPy(params_teob)
    hp_eob, hc_eob   = re_hp-1j*im_hp, re_hc-1j*im_hc
    
    ret = {}
        
    for mode, k in zip(mode_array, use_mode_lm):
                        
        hp, hc = hp_hc_one_mode(
            hflm[str(k)][0], 
            hflm[str(k)][1], 
            Mode(*mode), 
            np.pi/2. - coalescence_angle, 
            inclination
        )

        phasor = np.exp(2j * np.pi * dyn['tc'] * f)
        pre =  M**2 * eta / distance / AMP_SI_BASE / 2.
        ret[f'{mode[0]},{mode[1]}'] = {}
        ret[f'{mode[0]},{mode[1]}']['plus'] = hp * pre * phasor
        ret[f'{mode[0]},{mode[1]}']['cross'] = hc * pre * phasor

            
    # DEBUGGING PLOT, TO BE REMOVED
    # plus_est = np.zeros_like(hp_eob)
    # cross_est = np.zeros_like(hp_eob)
    # for key in ret:
    #     plus_est += ret[key]['plus']
    #     cross_est += ret[key]['cross']

    # import matplotlib.pyplot as plt
    # fig, axs = plt.subplots(2, 1, sharex=True)
    # axs[0].loglog(freqs, abs(plus_est / hp_eob), label='Total $|h_+ / h_+^{\mathrm{rec}}|$')
    # axs[0].loglog(freqs, abs(cross_est / hc_eob), label='Total $|h_\\times / h_\\times^{\mathrm{rec}}|$', ls='--')

    # axs[1].semilogx(freqs, np.unwrap(np.angle(plus_est / hp_eob)), label='Angle of $h_+ / h_+^{\mathrm{rec}}$ ')
    # axs[1].semilogx(freqs, np.unwrap(np.angle(cross_est / hc_eob)), label='Angle of $h_\\times / h_\\times^{\mathrm{rec}}$ ', ls='--')

    # axs[0].legend()
    # axs[1].legend()
    
    # axs[0].set_title(f'Modes: {mode_array}')
    
    # plt.savefig(f'{mode_array}_diagnostic.png')
    # plt.close()
    
    # END DEBUGGING PLOT, TO BE REMOVED

    return ret

if __name__ == '__main__':

    minimum_frequency = 20.
    maximum_frequency = 2**13
    sampling_frequency = maximum_frequency * 2
    reference_frequency = 20.
    waveform_approximant = 'TEOBResumSPA'
    mode_array = [
        [2,2], 
        [2,1], 
        [3,1],
        [3,2],
        [3,3],
        [4,4],
    ]
    cosmology = 'Planck18'
    
    from bilby.core.utils import logger
    
    outdir = "TEOB_Experiment"
    label = "BNS"
    bilby.core.utils.setup_logger(outdir=outdir, label=label)


    litle_extra_time = 10
    duration = bilby.gw.detector.get_safe_signal_duration(mass_1 = 1.4, 
                                                          mass_2 = 1.4, 
                                                          a_1 = 0.,
                                                          a_2 = 0., 
                                                          tilt_1 = 0., 
                                                          tilt_2 =0., 
                                                          flow=minimum_frequency) + litle_extra_time
    logger.info(f"Source duration = {duration} s + {litle_extra_time} s")
    
    # for key in ['total_mass', 'mass_1', 'mass_1_source', 'mass_2', 'mass_2_source']:
    #     injection_parameters.pop(key, None)
    
    start_time = 0.
    
    waveform_generator = bilby.gw.WaveformGenerator(
        duration=duration, 
        sampling_frequency=sampling_frequency,
        frequency_domain_source_model=teobresums_spa_bilby_wrapper,
        parameter_conversion=convert_to_teob_params,
        waveform_arguments=dict(waveform_approximant='TEOBResumSPA',
                                reference_frequency=reference_frequency,
                                minimum_frequency=minimum_frequency,
                                mode_array=mode_array))
    
    injection_parameters = dict(
        mass_1_source = 1.48, #Msun # median of GW170817
        mass_2_source = 1.28, #Msun # median of GW170817
        ra = 3.44616, #rad # median of GW170817
        dec = -0.408084, #rad # median of GW170817
        theta_jn = 1.3490658503988659, #rad
        psi = 1.57, #rad
        phase = 1.57, #rad
        geocent_time = 1187008882.4, #s # GW170817
        luminosity_distance = 400., #Mpc
        chi_1 = 0.0029, # median of GW170817
        chi_2 = 0.0014, # median of GW170817
        lambda_1 = 400.,
        lambda_2 = 400.,
    )
    injection_parameters['mass_ratio'] = bilby.gw.conversion.component_masses_to_mass_ratio(injection_parameters['mass_1_source'], injection_parameters['mass_2_source'])
    z = bilby.gw.conversion.luminosity_distance_to_redshift(injection_parameters['luminosity_distance'], cosmology=cosmology)
    
    injection_parameters['mass_1'] = injection_parameters['mass_1_source'] * (1 + z)
    injection_parameters['mass_2'] = injection_parameters['mass_2_source'] * (1 + z)
    injection_parameters['total_mass'] = injection_parameters['mass_1'] + injection_parameters['mass_2']    
    injection_parameters['chirp_mass'] = bilby.gw.conversion.component_masses_to_chirp_mass(injection_parameters['mass_1'], injection_parameters['mass_2'])

    freqs = waveform_generator.frequency_array
    
    strain = waveform_generator.frequency_domain_strain(injection_parameters)

    converted_injection_parameters, _ = waveform_generator.parameter_conversion(injection_parameters)
    logger.info(f"Generating waveform with injection parameters = {converted_injection_parameters}")
    waveform_polarizations = waveform_generator.frequency_domain_strain(converted_injection_parameters) 
    ifo_list = ['ET-EMR']
    ifos = bilby.gw.detector.InterferometerList(ifo_list)
    
    data = np.empty((7, len(freqs)), dtype=complex)
    data[0] = freqs

    for i, ifo in enumerate(ifos):
        h_full = ifo.get_detector_response_for_frequency_dependent_antenna_response(
            waveform_polarizations = waveform_polarizations,
            parameters = converted_injection_parameters,
            start_time = start_time,
            frequencies = freqs,
            earth_rotation_time_delay=False,
            earth_rotation_beam_patterns=False,
            finite_size=True)
        h_lwa = ifo.get_detector_response_for_frequency_dependent_antenna_response(
            waveform_polarizations = waveform_polarizations,
            parameters = converted_injection_parameters,
            start_time = start_time,
            frequencies = freqs,
            earth_rotation_time_delay=False,
            earth_rotation_beam_patterns=False,
            finite_size=False)

        data[i] = h_full
        data[i+3] = h_lwa
        
    np.savetxt('waveforms.txt', data)