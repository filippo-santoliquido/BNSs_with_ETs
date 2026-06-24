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
    mode_array = params.get('mode_array', [[2,2], [2,1], [3,2],[3,3],[4,4]])
    initial_frequency = params.get('initial_frequency', 20.)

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

    f, re_hp, im_hp, re_hc, im_hc, hlm, stuff, more_Stuff = EOBRun_module.EOBRunPy(params_teob)
    # hp_eob, hc_eob   = re_hp-1j*im_hp, re_hc-1j*im_hc
    
    breakpoint()
    
    # NEED TO OUTPUT A DICTIONARY IN THE FORM
    # res[string(m)]['plus'/'cross] = FD WAVEFORM
    res = {
        'plus': hp_eob,
        'cross': hc_eob,
    }
    return res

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

    
    minimum_frequency = 10
    maximum_frequency = 4096
    sampling_frequency = maximum_frequency * 2
    reference_frequency = 20
    waveform_approximant = 'TEOBResumSPA'
    mode_array = [[2,2], [2,1], [3,2],[3,3],[4,4]]


    freqs = np.geomspace(10, 4000, num=200)
    params = priors.sample() | {
        'mode_array': mode_array,
        'initial_frequency': freqs[0],
        'srate': sampling_frequency,
        }
    
    
    res = teobresums_spa_bilby_wrapper(
        freqs, **(convert_to_teob_params(params)[0])
    )
    
    plt.plot(freqs, abs(res['plus']),label='teob hp')
    plt.plot(freqs, abs(res['cross']), label='teob hp')

    # to adapt

    litle_extra_time = 100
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
    print('here')
    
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
    plt.plot(waveform_generator.frequency_array, abs(strain['plus']), label='bilby hp')
    plt.plot(waveform_generator.frequency_array, abs(strain['cross']), label='bilby hc')
    
    plt.legend()
    
    plt.show()