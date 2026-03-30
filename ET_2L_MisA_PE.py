# this ensures correct using of cores 
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import warnings
warnings.filterwarnings("ignore", "Wswiglal-redir-stdio")
import bilby
from bilby.core.utils import logger
import numpy as np
import pickle

# Set up a random seed for result reproducibility.
bilby.core.utils.random.seed(42)

# Specify the output directory and the name of the simulation.
outdir = "ET_2L_MisA"
label = "BNS"
bilby.core.utils.setup_logger(outdir=outdir, label=label)

cosmology = 'Planck18'

injection_parameters = dict(
    mass_1_source = 1.48, #Msun # median of GW170817
    mass_2_source = 1.28, #Msun # median of GW170817
    ra = 3.44616, #rad # median of GW170817
    dec = -0.408084, #rad # median of GW170817
    theta_jn = 2.5596915857494036, #rad # median of GW170817
    psi = 1.57, #rad
    phase = 1.57, #rad
    geocent_time = 1187008882.4, #s #  GW170817
    luminosity_distance = 1_000, #Mpc
    chi_1 = 0.0029, # median of GW170817
    chi_2 = 0.0014, # median of GW170817
    #a_1 = 0.,
    #a_2 = 0.,
    #tilt_1=0., #rad
    #tilt_2=0., #rad
    #phi_12=0., #rad
    #phi_jl=0., #rad
)

injection_parameters['mass_ratio'] = bilby.gw.conversion.component_masses_to_mass_ratio(injection_parameters['mass_1_source'], injection_parameters['mass_2_source'])

z = bilby.gw.conversion.luminosity_distance_to_redshift(injection_parameters['luminosity_distance'], cosmology=cosmology)
logger.info(f"Source injected at redshift = {z:.3f}")

injection_parameters['mass_1'] = injection_parameters['mass_1_source'] * (1+z)
injection_parameters['mass_2'] = injection_parameters['mass_2_source'] * (1+z)
injection_parameters['total_mass'] = injection_parameters['mass_1'] + injection_parameters['mass_2']
f_isco = 4_700 / injection_parameters['total_mass']
logger.info(f"f_{{ISCO}} = {f_isco:.1f} Hz")

injection_parameters['chirp_mass'] = bilby.gw.conversion.component_masses_to_chirp_mass(injection_parameters['mass_1'], injection_parameters['mass_2'])

 
minimum_frequency = 10
maximum_frequency = 4096
sampling_frequency = maximum_frequency * 2
reference_frequency = 20
waveform_approximant = 'IMRPhenomXPHM'
mode_array = [[2,2],[3,2],[3,3],[4,4]]

duration = bilby.gw.detector.get_safe_signal_duration(mass_1 = injection_parameters['mass_1'], 
                                                      mass_2 = injection_parameters['mass_2'], 
                                                      a_1 = 0, #injection_parameters['a_1'],
                                                      a_2 = 0, #injection_parameters['a_2'], 
                                                      tilt_1 = 0, #injection_parameters['tilt_1'], 
                                                      tilt_2 = 0, #injection_parameters['tilt_2'], 
                                                      flow=minimum_frequency)
logger.info(f"Source duration = {duration} s")

for key in ['total_mass', 'mass_1', 'mass_1_source', 'mass_2', 'mass_2_source']:
    injection_parameters.pop(key, None)

start_time = injection_parameters["geocent_time"] + 2 - duration


waveform_generator = bilby.gw.WaveformGenerator(duration=duration, 
                                                sampling_frequency=sampling_frequency,
                                                frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole_individual_modes,
                                                parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
                                                waveform_arguments=dict(waveform_approximant=waveform_approximant,
                                                                        reference_frequency=reference_frequency,
                                                                        minimum_frequency=minimum_frequency,
                                                                        mode_array=mode_array))

### Set up interferometers.  
# Load PSD from a file
psd = bilby.gw.detector.PowerSpectralDensity.from_power_spectral_density_file('ET_15_HF_psd.txt')

# Build the interferometer
ET_1L_IT = bilby.gw.detector.Interferometer(
    name='ET_1L_IT',
    power_spectral_density=psd,
    length=15,
    latitude=40.5166667,
    longitude=9.4166667,
    elevation=0,
    xarm_azimuth=0,
    yarm_azimuth=90,
    minimum_frequency=minimum_frequency,
    maximum_frequency=maximum_frequency
)

ET_1L_DE = bilby.gw.detector.Interferometer(
    name='ET_1L_DE',
    power_spectral_density=psd,
    length=15,
    latitude=51.275,
    longitude=14.100,
    elevation=0,
    xarm_azimuth=45,
    yarm_azimuth=135,
    minimum_frequency=minimum_frequency,
    maximum_frequency=maximum_frequency
)

### IFOs
ifos = bilby.gw.detector.InterferometerList([ET_1L_IT, ET_1L_DE])


frequencies = waveform_generator.frequency_array
idxs_above_minimum_frequency = frequencies > (minimum_frequency - (frequencies[1] - frequencies[0]))
freqs = frequencies[idxs_above_minimum_frequency]

converted_injection_parameters, _ = waveform_generator.parameter_conversion(injection_parameters)
logger.info(f"Injection parameters = {converted_injection_parameters}")
waveform_polarizations = waveform_generator.frequency_domain_strain(converted_injection_parameters) 
waveform_polarizations_reduced = {}

for key in waveform_polarizations.keys():
    waveform_polarizations_reduced[key] = {}
    waveform_polarizations_reduced[key]['plus'] = waveform_polarizations[key]['plus'][idxs_above_minimum_frequency]
    waveform_polarizations_reduced[key]['cross'] = waveform_polarizations[key]['cross'][idxs_above_minimum_frequency]

network_snr = 0
for ifo in ifos:
    h = np.zeros_like(waveform_generator.frequency_array, dtype=complex)
    # you need to do the following because here https://github.com/bilby-dev/bilby/blob/cde65c51c01b2215b30ceda7bd709bd0264e6538/bilby/gw/detector/interferometer.py#L493 .inject_signal uses by default .get_detector_response
    h[idxs_above_minimum_frequency] = ifo.get_detector_response_for_frequency_dependent_antenna_response(
        waveform_polarizations = waveform_polarizations_reduced,
        parameters = converted_injection_parameters,
        start_time = start_time,
        frequencies = freqs,
        earth_rotation_time_delay=True,
        earth_rotation_beam_patterns=True,
        finite_size=True)
    
    ifo.set_strain_data_from_frequency_domain_strain(
            h, start_time=start_time, frequency_array=frequencies
    )
    ifo.minimum_frequency = minimum_frequency

    snr = ifo.optimal_snr_squared(signal=ifo.frequency_domain_strain)
    snr = np.sqrt(snr.real)
    logger.info(f"Injected optimal SNR in {ifo.name} is {snr:.1f}.")
    network_snr += snr**2

    ifo.plot_data(signal=ifo.frequency_domain_strain, outdir=outdir, label=label)

logger.info(f"Network optimal SNR is {np.sqrt(network_snr):.1f}.")

logger.info(f"Saving data")
ifos.save_data(outdir)

# construct priors
priors = bilby.gw.prior.BBHPriorDict(aligned_spin=True)
for key in ["mass_1", "mass_2"]: #, "lambda_1", "lambda_2"]:
    priors.pop(key)
    

chirp_mass_min = injection_parameters["chirp_mass"] - 0.001
chirp_mass_max = injection_parameters["chirp_mass"] + 0.001

priors["chirp_mass"] = bilby.core.prior.Uniform(name='chirp_mass', minimum=chirp_mass_min, maximum=chirp_mass_max, unit = 'M$_\odot$')
priors["mass_ratio"] = bilby.core.prior.Uniform(name='mass_ratio', minimum=0.5, maximum=1)
priors["luminosity_distance"] = bilby.gw.prior.UniformSourceFrame(minimum=50, maximum=3_000.0, cosmology=cosmology,
                                                                  name='luminosity_distance', latex_label='$D_\mathrm{L}$',
                                                                  unit='Mpc', boundary=None)

### I am fixing the spins for now
#priors["chi_1"] = bilby.gw.prior.AlignedSpin(name='chi_1', a_prior=bilby.core.prior.Uniform(minimum=0, maximum=0.05))
#priors["chi_2"] = bilby.gw.prior.AlignedSpin(name='chi_2', a_prior=bilby.core.prior.Uniform(minimum=0, maximum=0.05))
priors["chi_1"] = bilby.core.prior.DeltaFunction(injection_parameters["chi_1"])
priors["chi_2"] = bilby.core.prior.DeltaFunction(injection_parameters["chi_2"])

priors['geocent_time'] = bilby.core.prior.Uniform(minimum=injection_parameters['geocent_time'] - 0.1,
                                                  maximum=injection_parameters['geocent_time'] + 0.1,
                                                  name='geocent_time', latex_label='$t_{\mathrm{geocent}}$', unit='$s$')


# set up likelihood
path_to_likelihood = os.path.join(outdir, f"likelihood_{label}.pickle")

if not os.path.exists(path_to_likelihood):
    search_waveform_generator_RB = bilby.gw.WaveformGenerator(duration=duration, 
                                                          sampling_frequency=sampling_frequency,
                                                              frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole_relative_binning_individual_modes,
                                                          parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
                                                          waveform_arguments=dict(waveform_approximant=waveform_approximant,
                                                                                  reference_frequency=reference_frequency,
                                                                                  minimum_frequency=minimum_frequency, 
                                                                                  mode_array=mode_array))
    priors['fiducial'] = 0    
    

    likelihood_RB = bilby.gw.likelihood.RelativeBinningGravitationalWaveTransientNextGenerationModebyMode(
        interferometers=ifos, 
        waveform_generator=search_waveform_generator_RB, 
        priors=priors,
        distance_marginalization=False,
        phase_marginalization=False, 
        time_reference = 'geocent',
        chi=5,
        epsilon=0.1,
        fiducial_parameters=injection_parameters,
        earth_rotation_time_delay = True,
        earth_rotation_beam_patterns = True,
        finite_size = True,
    )
    pickle.dump(likelihood_RB, open(path_to_likelihood, "wb"))

else:
    likelihood_RB = pickle.load(open(path_to_likelihood, "rb"))

# sampling
result = bilby.run_sampler(
    likelihood=likelihood_RB, 
    priors=priors, 
    sampler='nessai', 
    #use_ratio=True,
    nlive=1_000, 
    npool=16,
    injection_parameters=injection_parameters,
    outdir=outdir, label=label,
    result_class=bilby.gw.result.CBCResult)

### Make some plots
# Make a corner plot.
result.plot_corner(priors=priors)

# Make a sky map
result.plot_skymap(maxpts=2_000, jobs=5)