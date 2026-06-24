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

def bilby_to_teobresums_conversion(params):
    
        #unwrap lm modes
    if params['lmax'] == 0:
        modes = [1]
    else:
        modes = l_to_k(params['lmax'],remove_ks=[3,4,5,6,7])

    # set TEOB dict
    params_teob = { 'M':                    params['mtot'],
                    'q':                    params['q'],
                    'chi1':                 params['s1z'],
                    'chi2':                 params['s2z'],
                    'chi1z':                params['s1z'],
                    'chi2z':                params['s2z'],
                    'LambdaAl2':            params['lambda1'],
                    'LambdaBl2':            params['lambda2'],
                    'distance':             params['distance'],
                    'inclination':          params['iota'],
                    'coalescence_angle':    params['phi_ref'],
                    'srate':                params['srate'],
                    'srate_interp':         params['srate'],
                    'use_geometric_units':  "no",
                    'output_hpc':           "no",
                    'output_multipoles':    "no",
                    'use_mode_lm':          modes,
                    'domain':               1,
                    'interp_freqs':         "yes",
                    'freqs':                freqs.tolist(),
                    'initial_frequency':    params['f_min'],
                    'model':                'Giotto'
                    }

    if params['eccentricity'] != 0:
        params_teob['ecc'] = params['eccentricity']

    if params['s1x'] != 0:
        params_teob['chi1x'] = params['s1x']
    if params['s1y'] != 0:
        params_teob['chi1y'] = params['s1y']
    if params['s2x'] != 0:
        params_teob['chi2x'] = params['s2x']
    if params['s2y'] != 0:
        params_teob['chi2y'] = params['s2y']
    check = params['s1x']**2+params['s1y']**2+params['s2x']**2+params['s2y']**2
    if check > 1e-7:
        params_teob['use_spins'] = 2

    f , rhplus, ihplus, rhcross, ihcross = teobresums(params_teob)
    return rhplus-1j*ihplus, rhcross-1j*ihcross

    # OLD VERSION
    res = {}

    res["chirp_mass"] = parameter_dict["chirp_mass"]
    res["mass_ratio"] = parameter_dict["mass_ratio"]

    q = res["mass_ratio"]
    eta = q / (1 + q) ** 2
    total_mass = res["chirp_mass"] / eta ** (3 / 5)
    m1 = total_mass * q / (1 + q)

    # clipping to prevent rounding errors when q=1
    m2 = np.clip(total_mass / (1 + q), 0, m1)

    res["phase"] = parameter_dict["phase"]
    res["luminosity_distance"] = parameter_dict["luminosity_distance"]
    res["time_at_center"] = parameter_dict["time_at_center"]
    res["time_at_center_baseline"] = parameter_dict.get("time_at_center_baseline", 0.)

    res["right_ascension"] = float(parameter_dict["ra"])
    res["declination"] = float(parameter_dict["dec"])
    res["inclination"] = parameter_dict[
        "theta_jn"
    ]  # this is not exactly true but it'll do for now
    res["polarization"] = parameter_dict["psi"]
    res["spin_1z"] = parameter_dict["chi_1"]
    res["spin_2z"] = parameter_dict["chi_2"]
    res["lambda_eff"] = compute_lambda_tilde(
        m1, m2, parameter_dict["lambda_1"], parameter_dict["lambda_2"]
    )
    res["d_lambda"] = compute_delta_lambda(
        m1, m2, parameter_dict["lambda_1"], parameter_dict["lambda_2"]
    )

    return res


# co-precessing modes allowed, assumes m>0
TEOB_DALI_MODES_CP = [(2, 2), (2, 1), (3, 3), (4, 4)]

# reversed dictionary to back-reference the modes
# extended for precession
TEOB_DALI_MODES_FROM_K = {}
for mode in TEOB_DALI_MODES_CP:
    ell, emm = mode
    TEOB_DALI_MODES_FROM_K[str(modes_to_k([mode])[0])] = mode
    TEOB_DALI_MODES_FROM_K["-" + str(modes_to_k([mode])[0])] = (ell, -emm)
    TEOB_DALI_MODES_FROM_K[f"{ell}0"] = (ell, 0)


class TEOBResumSWithPM(bilby.gw.waveform_generator.WaveformGenerator):
    """
    Implements a wrapper for the eccentric, time domain
    EOB model TEOBResumS-DALI.
    """

    def __init__(self, **kwargs):
        super().__init__()

        self.available_modes = TEOB_DALI_MODES_CP
        self._update_domains()

    @property
    def _available_modes_teob_convention(self):
        return modes_to_k(self.available_modes)

    def generate_td_modes(self, **parameters):
        # remove fixed and model-dependent pars from parameters
        fixed_pars = {}
        for key in self.metadata["optional_parameters"]:
            val = parameters.pop(key, None)
            if val is not None:
                fixed_pars[key] = val

        self.parameter_check(
            units_sys="Cosmo",
            extra_parameters=self.metadata["extra_parameters"],
            **parameters,
        )
        self.waveform_dict = self._strip_units(self.waveform_dict)
        self.waveform_dict.update(**fixed_pars)
        parameters = convert_parameters_to_teob(self.waveform_dict)

        if "ModeArray" in fixed_pars:
            for mode in fixed_pars["ModeArray"]:
                if tuple(mode) not in TEOB_DALI_MODES_CP:
                    raise ValueError(f"Available modes are {TEOB_DALI_MODES_CP}")
            self.available_modes = fixed_pars["ModeArray"]

        parameters["use_mode_lm"] = self._available_modes_teob_convention

        t, hp, hc, htlm, dyn = EOBRun_module.EOBRunPy(parameters)

        hlm_reindexed = self._to_gwpy_series(
            {
                TEOB_DALI_MODES_FROM_K[ind]: - mode_wf[0] * np.exp(-1j * mode_wf[1])
                for ind, mode_wf in htlm.items()
            },
            t,
        )

        return GravitationalWaveModes(hlm_reindexed)

    def generate_td_waveform(self, **parameters):
        theta, phi = parameters["inclination"], parameters["phi_ref"]
        hlm = self.generate_td_modes(**parameters)
        hp, hc = hlm(theta, np.pi / 2. * u.rad - phi)

        nu = compute_symmetric_mass_ratio(self.waveform_dict)

        distance_rescaling = (
            (
                nu
                * (parameters["mass1"] + parameters["mass2"])
                / parameters["distance"]
                * ac.G
                / ac.c**2
            )
            .to(u.dimensionless_unscaled)
            .value
        )

        hp = hp * distance_rescaling
        hc = hc * distance_rescaling

        hp, hc = TimeSeries(hp, name="hplus"), TimeSeries(hc, name="hcross")
        return hp, hc

    def _to_gwpy_series(self, modes_dict, times):
        """
        Iterate over the dict and return a dict of gwpy TimeSeries objects.
        TEOBResumS only outputs the positive-m modes, but in order
        to correctly recover the signal we also need the negative-m ones,
        which can be obtained by symmetry.
        """
        gwpy_dict = {}
        for ellm, mode in modes_dict.items():
            l, m = ellm
            gwpy_dict[ellm] = TimeSeries(mode, times=times, name=f"h_{l}_{m}")
            if (l, -m) not in modes_dict.keys() and m != 0:
                gwpy_dict[(l, -m)] = TimeSeries(
                    (-1) ** l * np.conj(mode), times=times, name=f"h_{l}_-{m}"
                )
        return gwpy_dict

    def _strip_units(self, waveform_dict):
        new_dc = {}
        for key in waveform_dict.keys():
            if isinstance(waveform_dict[key], u.Quantity):
                new_dc[key] = waveform_dict[key].value
            else:
                new_dc[key] = waveform_dict[key]
        return new_dc


def convert_parameters_to_teob(parameter_dict):
    fmin, dt = parameter_dict["f22_start"], parameter_dict["deltaT"]
    m1, m2 = parameter_dict["mass1"], parameter_dict["mass2"]

    if "true_anomaly" in parameter_dict:
        if parameter_dict["meanPerAno"] != 0.0:
            raise ValueError("Please give only one of 'true_anomaly' or 'meanPerAno'")
        true_anomaly = parameter_dict["true_anomaly"]
    else:
        true_anomaly = true_anomaly_from_eccentric(
            eccentric_anomaly_from_mean(
                parameter_dict["meanPerAno"], parameter_dict["eccentricity"]
            ),
            parameter_dict["eccentricity"],
        )

    q = m1 / m2
    return {
        "M": (m1 + m2),
        "q": q,
        "chi1x": parameter_dict["spin1x"],
        "chi1y": parameter_dict["spin1y"],
        "chi1z": parameter_dict["spin1z"],
        "chi2x": parameter_dict["spin2x"],
        "chi2y": parameter_dict["spin2y"],
        "chi2z": parameter_dict["spin2z"],
        "ecc": parameter_dict["eccentricity"],
        "inclination": parameter_dict["inclination"],
        "coalescence_angle": np.pi / 2 - parameter_dict["phi_ref"],
        "srate_interp": 1 / dt,
        "initial_frequency": fmin,
        "distance": parameter_dict["distance"],
        "anomaly": true_anomaly,
        "arg_out": "yes",
        "interp_uniform_grid": "yes",
        "use_geometric_units": "no",
    }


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
                    'use_mode_lm':          modes_to_k(params['mode_array']),
                    'domain':               1,
                    'interp_freqs':         "yes",
                    # 'freqs':                freqs.tolist(),
                    'initial_frequency':    params["reference_frequency"],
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
                    'output_multipoles':    "no",
                    'use_mode_lm':          use_mode_lm,
                    'domain':               1,
                    'interp_freqs':         "yes",
                    'freqs':                freqs.tolist(),
                    'initial_frequency':    initial_frequency,
                    }

    f, re_hp, im_hp, re_hc, im_hc = EOBRun_module.EOBRunPy(params_teob)
    hp_eob, hc_eob   = re_hp-1j*im_hp, re_hc-1j*im_hc
    return hp_eob , hc_eob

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
        'reference_frequency': freqs[0],
        'srate': sampling_frequency,
        }
    
    
    hp, hc = teobresums_spa_bilby_wrapper(
        freqs, **(convert_to_teob_params(params)[0])
    )
    
    plt.plot(freqs, abs(hp),label='teob hp')
    plt.plot(freqs, abs(hc), label='teob hp')

    # to adapt

    litle_extra_time = 400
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
    plt.plot(waveform_generator.frequency_array, abs(strain[0]), label='bilby hp')
    plt.plot(waveform_generator.frequency_array, abs(strain[1]), label='bilby hc')
    
    plt.legend()
    
    plt.show()