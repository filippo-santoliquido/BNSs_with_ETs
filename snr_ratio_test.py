# Fairness check (JT's suggestion):
# Compute the network optimal SNRs rho_opt,2L and rho_opt,Delta over a population
# of injections where we randomize sky position, polarization, and inclination,
# keeping all intrinsic parameters (and the distance) fixed. The ratio
# rho_opt,2L / rho_opt,Delta is then histogrammed in post-processing.
#
# This script ONLY computes and saves a dataframe of {injected params, SNR_2L,
# SNR_Delta}. No waveforms, no plots.
#
# Notes on the setup:
#   * Distance is an overall amplitude factor and cancels in the ratio; fixed.
#   * Only {ra, dec, psi, theta_jn} are varied, drawn from the standard Bilby
#     priors for consistency with the rest of the analysis. ra/dec/psi enter
#     only through the projection; theta_jn changes the h+/hx balance, which the
#     two geometries respond to differently, so it is randomized too.
#   * geocent_time is fixed; the uniform-in-ra prior carries the sidereal
#     orientation, so randomizing both would be redundant.
#   * The projection uses the SAME frequency-dependent antenna response
#     (Earth rotation + beam patterns + finite size) as the injection script.

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import warnings
warnings.filterwarnings("ignore", "Wswiglal-redir-stdio")
import bilby
from bilby.core.utils import logger
import numpy as np
import pandas as pd
import multiprocessing
from tqdm import tqdm

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
N_SAMPLES = 1000           
SEED = 42
NPOOL = 6
OUTDIR = "snr_ratio_test"

# Detector lists for the two configurations (must match the injection script)
IFO_LIST_DELTA = ['ET-EMR']
IFO_LIST_2L = ['ET_1L_IT', 'ET_1L_DE']

cosmology = 'Planck18'

# Frequency / waveform settings (identical to the injection script)
minimum_frequency = 6
maximum_frequency = 4096
sampling_frequency = maximum_frequency * 2
reference_frequency = 20
waveform_approximant = 'IMRPhenomXPHM'
mode_array = [[2, 2], [3, 2], [3, 3], [4, 4]]
little_extra_time = 400


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def build_waveform_generator(duration):
    return bilby.gw.WaveformGenerator(
        duration=duration,
        sampling_frequency=sampling_frequency,
        frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole_individual_modes,
        parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
        waveform_arguments=dict(waveform_approximant=waveform_approximant,
                                reference_frequency=reference_frequency,
                                minimum_frequency=minimum_frequency,
                                mode_array=mode_array))


def setup_ifos(ifo_list, duration, start_time):
    """InterferometerList with the frequency grid set up (zero noise) so that
    optimal_snr_squared has a PSD array and frequency mask to work with."""
    ifos = bilby.gw.detector.InterferometerList(ifo_list)
    for ifo in ifos:
        ifo.minimum_frequency = minimum_frequency
        ifo.maximum_frequency = maximum_frequency
        ifo.set_strain_data_from_zero_noise(
            sampling_frequency=sampling_frequency,
            duration=duration,
            start_time=start_time)
    return ifos


# ----------------------------------------------------------------------------
# Worker globals (built per process; scalars like duration/start_time/idxs come
# from the forked parent)
# ----------------------------------------------------------------------------
def _init_worker():
    global _wfg, _ifos_delta, _ifos_2L
    _wfg = build_waveform_generator(duration)
    _ifos_delta = setup_ifos(IFO_LIST_DELTA, duration, start_time)
    _ifos_2L = setup_ifos(IFO_LIST_2L, duration, start_time)


def _network_snr(ifos, converted, pols_reduced):
    snr2 = 0.0
    for ifo in ifos:
        h = np.zeros(n_freq, dtype=complex)
        h[idxs_above_minimum_frequency] = \
            ifo.get_detector_response_for_frequency_dependent_antenna_response(
                waveform_polarizations=pols_reduced,
                parameters=converted,
                start_time=start_time,
                frequencies=freqs,
                earth_rotation_time_delay=True,
                earth_rotation_beam_patterns=True,
                finite_size=True)
        snr2 += ifo.optimal_snr_squared(signal=h).real
    return np.sqrt(snr2)


def _eval_one(params):
    """Generate the waveform once, project onto both configurations, return SNRs."""
    converted, _ = _wfg.parameter_conversion(params)
    pols = _wfg.frequency_domain_strain(converted)

    pols_reduced = {}
    for key in pols.keys():
        pols_reduced[key] = {
            'plus':  pols[key]['plus'][idxs_above_minimum_frequency],
            'cross': pols[key]['cross'][idxs_above_minimum_frequency],
        }

    snr_delta = _network_snr(_ifos_delta, converted, pols_reduced)
    snr_2L = _network_snr(_ifos_2L, converted, pols_reduced)
    return dict(ra=params['ra'], dec=params['dec'], psi=params['psi'],
                theta_jn=params['theta_jn'], snr_2L=snr_2L, snr_Delta=snr_delta)


# ----------------------------------------------------------------------------
if __name__ == "__main__":

    bilby.core.utils.setup_logger(outdir=OUTDIR, label="snr_ratio")
    bilby.core.utils.random.seed(SEED)

    # --- Base (fixed) injection parameters -----------------------------------
    base = dict(
        mass_1_source=1.48,   # Msun, median of GW170817
        mass_2_source=1.28,   # Msun, median of GW170817
        theta_jn=0.3490658503988659,  # overridden per sample
        psi=1.57,                      # overridden per sample
        phase=1.57,
        ra=3.44616,                    # overridden per sample
        dec=-0.408084,                 # overridden per sample
        geocent_time=1187008882.4,     # GW170817
        luminosity_distance=2000,      # Mpc (fixed; cancels in the ratio)
        chi_1=0.0029,
        chi_2=0.0014,
    )

    base['mass_ratio'] = bilby.gw.conversion.component_masses_to_mass_ratio(
        base['mass_1_source'], base['mass_2_source'])

    z = bilby.gw.conversion.luminosity_distance_to_redshift(
        base['luminosity_distance'], cosmology=cosmology)
    logger.info(f"Source injected at redshift = {z:.3f}")

    base['mass_1'] = base['mass_1_source'] * (1 + z)
    base['mass_2'] = base['mass_2_source'] * (1 + z)
    base['chirp_mass'] = bilby.gw.conversion.component_masses_to_chirp_mass(
        base['mass_1'], base['mass_2'])

    # --- Duration: depends only on (fixed) masses/spins, so compute once -----
    duration = bilby.gw.detector.get_safe_signal_duration(
        mass_1=base['mass_1'],
        mass_2=base['mass_2'],
        a_1=np.abs(base['chi_1']),
        a_2=np.abs(base['chi_2']),
        tilt_1=np.arccos(np.sign(base['chi_1'])),
        tilt_2=np.arccos(np.sign(base['chi_2'])),
        flow=minimum_frequency) + little_extra_time
    logger.info(f"Source duration = {duration} s")

    for key in ['mass_1', 'mass_1_source', 'mass_2', 'mass_2_source']:
        base.pop(key, None)

    start_time = base["geocent_time"] + 2 - duration

    # --- Frequency grid (shared by all samples) ------------------------------
    waveform_generator = build_waveform_generator(duration)
    frequencies = waveform_generator.frequency_array
    n_freq = len(frequencies)
    idxs_above_minimum_frequency = frequencies > (minimum_frequency - (frequencies[1] - frequencies[0]))
    freqs = frequencies[idxs_above_minimum_frequency]

    # --- Draw the randomized population from standard Bilby priors ------------
    prior = bilby.core.prior.PriorDict(dict(
        ra=bilby.core.prior.Uniform(0.0, 2 * np.pi, boundary='periodic'),
        dec=bilby.core.prior.Cosine(),
        psi=bilby.core.prior.Uniform(0.0, np.pi, boundary='periodic'),
        theta_jn=bilby.core.prior.Sine(),
    ))
    samples = prior.sample(N_SAMPLES)

    param_records = [
        {**base,
         'ra': samples['ra'][i], 'dec': samples['dec'][i],
         'psi': samples['psi'][i], 'theta_jn': samples['theta_jn'][i]}
        for i in range(N_SAMPLES)
    ]

    # --- Compute SNRs for the population in parallel --------------------------
    logger.info(f"Evaluating {N_SAMPLES} randomized injections on {NPOOL} cores")
    with multiprocessing.Pool(processes=NPOOL, initializer=_init_worker) as pool:
        records = list(tqdm(
            pool.imap(_eval_one, param_records,
                      chunksize=max(1, N_SAMPLES // NPOOL)),
            total=N_SAMPLES, desc="Computing SNRs"))

    df = pd.DataFrame(records)
    df['ratio'] = df['snr_2L'] / df['snr_Delta']

    # --- Save -----------------------------------------------------------------
    os.makedirs(OUTDIR, exist_ok=True)
    pop_path = os.path.join(OUTDIR, "snr_ratio_population.csv")
    df.to_csv(pop_path, index=False)
    logger.info(f"Population saved to {pop_path}")
