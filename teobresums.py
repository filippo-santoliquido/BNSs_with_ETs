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

    if mode.l % 2 == 0:
        pr =  amp * (cosPhi*(Y_real - Y_real_mneg) - sinPhi* (Y_imag + Y_imag_mneg))
        pi =  amp * (cosPhi*(Y_imag + Y_imag_mneg) + sinPhi* (Y_real - Y_real_mneg))
        cr =  amp * (cosPhipm* (Y_real + Y_real_mneg) - sinPhipm* (Y_imag - Y_imag_mneg))
        ci =  amp * (cosPhipm* (Y_imag - Y_imag_mneg) + sinPhipm* (Y_real + Y_real_mneg))
    else:
        pr =  amp * (cosPhi* (Y_real + Y_real_mneg) - sinPhi* (Y_imag - Y_imag_mneg))
        pi =  amp * (cosPhi* (Y_imag - Y_imag_mneg) + sinPhi* (Y_real + Y_real_mneg))
        cr =  amp * (cosPhipm* (Y_real - Y_real_mneg) - sinPhipm* (Y_imag + Y_imag_mneg))
        ci =  amp * (cosPhipm* (Y_imag + Y_imag_mneg) + sinPhipm* (Y_real - Y_real_mneg))

    return pr - 1j * pi, cr - 1j * ci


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
                    'output_multipoles':    "yes",
                    'use_mode_lm':          use_mode_lm,
                    'domain':               1,
                    'interp_freqs':         "yes",
                    'freqs':                freqs,
                    'initial_frequency':    waveform_kwargs['minimum_frequency'] / max_m,
                    'reference_frequency':  waveform_kwargs["reference_frequency"],
                    'arg_out':              "yes",
    }

    
    eta = q / (1 + q) ** 2

    mode_array = kwargs.get('mode_array')

    f, re_hp, im_hp, re_hc, im_hc, hflm, htlm, dyn = EOBRun_module.EOBRunPy(params_teob)
    hp_eob, hc_eob   = re_hp-1j*im_hp, re_hc-1j*im_hc
    
    ret = {}
        
    for mode, k in zip(mode_array, use_mode_lm):
                        
        hp, hc = hp_hc_one_mode(hflm[str(k)][0], hflm[str(k)][1], Mode(*mode), np.pi/2. - coalescence_angle, inclination)
        
        pre =  M**2 * eta / distance / AMP_SI_BASE / 2.
        ret[f'{mode[0]},{mode[1]}'] = {}
        ret[f'{mode[0]},{mode[1]}']['plus'] = hp * pre
        ret[f'{mode[0]},{mode[1]}']['cross'] = hc * pre
        
            
    # DEBUGGING PLOT, TO BE REMOVED
    plus_est = np.zeros_like(hp_eob)
    cross_est = np.zeros_like(hp_eob)
    for key in ret:
        plus_est += ret[key]['plus']
        cross_est += ret[key]['cross']

    import matplotlib.pyplot as plt
    plt.loglog(freqs, abs(plus_est), label='Total $|h_+|$ Reconstructed')
    plt.loglog(freqs, abs(hp_eob), label='Total $|h_+|$ from TEOB', ls='--')

    plt.loglog(freqs, abs(cross_est), label='Total $|h_\\times|$ Reconstructed')
    plt.loglog(freqs, abs(hc_eob), label='Total $|h_\\times|$ from TEOB', ls='--')

    plt.legend()
    plt.show()
    plt.close()

    # END DEBUGGING PLOT, TO BE REMOVED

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

def effect_comparison_plot():
    
    # from bilby.gw.prior import PriorDict
    import matplotlib.pyplot as plt 
    
    # priors = PriorDict({
    #     'mass_ratio': bilby.gw.prior.UniformInComponentsMassRatio(minimum=0.5, maximum=1, name='mass_ratio', latex_label='$q$', unit=None, boundary=None, equal_mass=False), 
    #     'chirp_mass': bilby.gw.prior.UniformInComponentsChirpMass(minimum=1, maximum=1.3, name='chirp_mass', latex_label='$\\mathcal{M}$', unit=None, boundary=None), 
    #     'dec': bilby.core.prior.Cosine(minimum=-np.pi/2., maximum=np.pi/2., name='dec', latex_label='$\\mathrm{DEC}$', unit=None, boundary=None), 
    #     'ra': bilby.core.prior.Uniform(minimum=0., maximum=2*np.pi, name='ra', latex_label='$\\mathrm{RA}$'),
    #     'luminosity_distance': bilby.gw.prior.UniformSourceFrame(minimum=5.0, maximum=100.0, cosmology='Planck15', name='luminosity_distance', latex_label='$d_L$', unit='Mpc', boundary=None), 
    #     'theta_jn': bilby.core.prior.Sine(minimum=0, maximum=3.141592653589793, name='theta_jn', latex_label='$\\theta_{JN}$', unit=None, boundary=None),
    #     'psi': bilby.core.prior.Uniform(minimum=0, maximum=3.141592653589793, name='psi', latex_label='$\\psi$', unit=None, boundary='periodic'), 
    #     'phase': bilby.core.prior.Uniform(minimum=0, maximum=6.283185307179586, name='phase', latex_label='$\\phi$', unit=None, boundary='periodic'), 
    #     'chi_1':  bilby.gw.prior.AlignedSpin(
    #         a_prior=bilby.gw.prior.Uniform(minimum=0, maximum=0.9, name=None, latex_label=None, unit=None, boundary=None), 
    #         z_prior=bilby.gw.prior.Uniform(minimum=-1, maximum=1, name=None, latex_label=None, unit=None, boundary=None), 
    #         name='chi_1', latex_label='$\\chi_1$', unit=None, boundary=None, minimum=-0.9, maximum=0.9), 
    #     'chi_2': bilby.gw.prior.AlignedSpin(
    #         a_prior=bilby.gw.prior.Uniform(minimum=0, maximum=0.9, name=None, latex_label=None, unit=None, boundary=None), 
    #         z_prior=bilby.gw.prior.Uniform(minimum=-1, maximum=1, name=None, latex_label=None, unit=None, boundary=None), 
    #         name='chi_2', latex_label='$\\chi_2$', unit=None, boundary=None, minimum=-0.9, maximum=0.9), 
    #     'lambda_1': bilby.core.prior.Uniform(minimum=0, maximum=2000, name='lambda_1', latex_label='$\\lambda_1$', unit=None, boundary=None), 
    #     'lambda_2': bilby.core.prior.Uniform(minimum=0, maximum=2000, name='lambda_1', latex_label='$\\lambda_2$', unit=None, boundary=None), 
    #     'geocent_time': bilby.core.prior.Uniform(minimum=-2, maximum=+2, name='geocent_time', latex_label='$t_c$', unit='s', boundary=None),
    # })

    
    minimum_frequency = 5.
    maximum_frequency = 4096
    sampling_frequency = maximum_frequency * 2
    reference_frequency = 5.
    waveform_approximant = 'TEOBResumSPA'
    mode_array = [
        [2,2], 
        # [2,1], 
        # [3,2],
        [3,3],
        [4,4]
    ]


    # np.random.seed(141)
    # params = priors.sample() | {
    #     'mode_array': mode_array,
    #     'initial_frequency': freqs[0],
    #     'srate': sampling_frequency,
    #     }
    
    
    # res = teobresums_spa_bilby_wrapper(
    #     freqs, **(convert_to_teob_params(params)[0])
    # )
    
    # plt.plot(freqs, abs(res['plus']),label='teob hp')
    # plt.plot(freqs, abs(res['cross']), label='teob hp')

    # to adapt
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
    logger.info(f"Source injected at redshift = {z:.3f}")
    
    injection_parameters['mass_1'] = injection_parameters['mass_1_source'] * (1 + z)
    injection_parameters['mass_2'] = injection_parameters['mass_2_source'] * (1 + z)
    injection_parameters['total_mass'] = injection_parameters['mass_1'] + injection_parameters['mass_2']
    f_isco = 4_700 / injection_parameters['total_mass']
    logger.info(f"f_{{ISCO}} = {f_isco:.1f} Hz")
    
    injection_parameters['chirp_mass'] = bilby.gw.conversion.component_masses_to_chirp_mass(injection_parameters['mass_1'], injection_parameters['mass_2'])

    freqs = np.geomspace(2, 4096, num=20000)
    waveform_generator.frequency_array = freqs
    
    strain = waveform_generator.frequency_domain_strain(injection_parameters)
    # plt.plot(waveform_generator.frequency_array, abs(strain['plus']), label='bilby hp')
    # plt.plot(waveform_generator.frequency_array, abs(strain['cross']), label='bilby hc')
    
    # plt.legend()
    
    # plt.show()
    # freqs = frequencies

    converted_injection_parameters, _ = waveform_generator.parameter_conversion(injection_parameters)
    logger.info(f"Generating waveform with injection parameters = {converted_injection_parameters}")
    waveform_polarizations = waveform_generator.frequency_domain_strain(converted_injection_parameters) 

    converted_injection_parameters, _ = waveform_generator.parameter_conversion(injection_parameters | {'lambda_1': 0., 'lambda_2': 0.})
    waveform_polarizations_bbh = waveform_generator.frequency_domain_strain(converted_injection_parameters)

    # waveform_polarizations_reduced = {}

    ### Set up interferometers.  
    ### IFOs
    detectors = 'Delta'
    
    if detectors == 'Delta':
        ifo_list = ['ET-EMR']
    elif detectors == '2L_MisA':
        ifo_list = ['ET_1L_IT','ET_1L_DE']
    ifos = bilby.gw.detector.InterferometerList(ifo_list)
    # data_filenames = []
    # for ifo in ifos:
    #     data_filenames.append(f"{outdir}/{ifo.name}_frequency_domain_data.dat")


    for ifo in ifos:
        # you need to do the following because here https://github.com/bilby-dev/bilby/blob/cde65c51c01b2215b30ceda7bd709bd0264e6538/bilby/gw/detector/interferometer.py#L493 .inject_signal uses by default .get_detector_response
        
        fig, ax = plt.subplots(2, 1, sharex=True, height_ratios=[2, 1], figsize=(8, 6))
        ax, ax_phase = ax

        h_full = ifo.get_detector_response_for_frequency_dependent_antenna_response(
            waveform_polarizations = waveform_polarizations,
            parameters = converted_injection_parameters,
            start_time = start_time,
            frequencies = freqs,
            earth_rotation_time_delay=True,
            earth_rotation_beam_patterns=True,
            finite_size=True) 
            

        ifo.set_strain_data_from_frequency_domain_strain(
            h_full, start_time=start_time, frequency_array=freqs
        )
        ax.loglog(freqs,
            ifo.amplitude_spectral_density_array * np.sqrt(freqs),
            color='C1', lw=1.0, label=ifo.name + ' High Frequency noise')
    
        # ifo.set_strain_data_from_frequency_domain_strain(
        #     h, start_time=start_time, frequency_array=freqs
        # )
        ax.loglog(freqs,
                    2 * abs(h_full) * freqs,
                    color='C3',
                    label='Full physical signal',
                    zorder=3)

        h_norot = ifo.get_detector_response_for_frequency_dependent_antenna_response(
            waveform_polarizations = waveform_polarizations,
            parameters = converted_injection_parameters,
            start_time = start_time,
            frequencies = freqs,
            earth_rotation_time_delay=False,
            earth_rotation_beam_patterns=False,
            finite_size=True) 
    

        ax.loglog(freqs,
                    2 * abs(h_norot) * freqs,
                    color='C2',
                    ls=':',
                    label='Without Earth rotation')
        deph2 = np.unwrap(np.angle(h_norot/h_full)[::-1])[::-1]
        ax_phase.semilogx(freqs,
                    np.rad2deg(deph2),
                    color='C2',
                    ls=':',
                    label='Without Earth rotation')

        h_lwa = ifo.get_detector_response_for_frequency_dependent_antenna_response(
            waveform_polarizations = waveform_polarizations,
            parameters = converted_injection_parameters,
            start_time = start_time,
            frequencies = freqs,
            earth_rotation_time_delay=True,
            earth_rotation_beam_patterns=True,
            finite_size=False)
    
        # ifo.set_strain_data_from_frequency_domain_strain(
        #     h, start_time=start_time, frequency_array=freqs
        # )
        ax.loglog(freqs,
                    2 * abs(h_lwa) * freqs,
                    color='C4',
                    ls='--',
                    label='Long Wavelength approximation')
        deph = np.unwrap(np.angle(h_lwa/h_full))
        ax_phase.semilogx(freqs,
                    np.rad2deg(deph),
                    color='C4',
                    ls='--',
                    label='Long Wavelength approximation')

        h_bbh = ifo.get_detector_response_for_frequency_dependent_antenna_response(
            waveform_polarizations = waveform_polarizations_bbh,
            parameters = converted_injection_parameters,
            start_time = start_time,
            frequencies = freqs,
            earth_rotation_time_delay=True,
            earth_rotation_beam_patterns=True,
            finite_size=True) 

        ax.loglog(freqs,
                    2 * abs(h_bbh) * freqs,
                    color='C5',
                    ls='-.',
                    label='BBH waveform')
        deph3 = np.unwrap(np.angle(h_bbh/h_full))
        ax_phase.semilogx(freqs,
                    np.rad2deg(deph3),
                    color='C5',
                    ls='-.',
                    label='BBH waveform')


        ax_phase.set_ylabel('Dephasing [deg]')
        ax_phase.set_ylim(-20, 20)

        
        ax.grid(True)
        ax.set_ylabel(r'Characteristic strain')
        ax_phase.set_xlabel(r'Frequency [Hz]')
        ax.legend(loc='best')
        ax_phase.legend(loc='best')
        fig.tight_layout()
        ax.set_xlim(freqs[0], freqs[-1])
        ax.set_ylim(1e-24, 1e-21)

        plt.savefig(f'{outdir}/{ifo.name}.png', dpi=300)
        # plt.show()
        plt.close()

if __name__ == '__main__':

    minimum_frequency = 5.
    maximum_frequency = 4096
    sampling_frequency = maximum_frequency * 2
    reference_frequency = 5.
    waveform_approximant = 'TEOBResumSPA'
    mode_array = [
        [2,2], 
        [2,1], 
        [3,2],
        [3,3],
        [4,4]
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

    freqs = np.geomspace(2, 4096, num=20000)
    waveform_generator.frequency_array = freqs
    
    strain = waveform_generator.frequency_domain_strain(injection_parameters)
