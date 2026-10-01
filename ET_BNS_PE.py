# this ensures correct using of cores 
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import shutil, pathlib

import warnings
warnings.filterwarnings("ignore", "Wswiglal-redir-stdio")
import bilby
from bilby.core.utils import logger
import numpy as np
import pandas as pd
import pickle
from copy import deepcopy
from tqdm import tqdm
import multiprocessing
import glob
import argparse

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="ET BNS parameter estimation")
    parser.add_argument("--detectors", type=str, required=True,
                        choices=["Delta", "2L_MisA"],
                        help="Detector configuration")
    parser.add_argument("--luminosity-distance", type=float, required=True,
                        help="Luminosity distance in Mpc")
    parser.add_argument("--theta-jn", type=float, required=True,
                        help="Inclination angle theta_jn in radians")
    parser.add_argument("--ra", type=float, required=True,
                        help="Right ascension in radians")
    parser.add_argument("--dec", type=float, required=True,
                        help="Declination in radians")
    parser.add_argument("--fsr", type=int, required=True,
                        help="Finite-size detector response: 1 = full response, "
                         "0 = long-wavelength approximation (LWA)")
    parser.add_argument("--earth", type=int, required=True,
                        help="Earth rotation over the signal duration: 1 = include, 0 = static detector")
    parser.add_argument("--hom", type=int, required=True,
                        help="Higher-order modes: 1 = [(2,2),(2,1),(3,2),(3,3),(4,4)], "
                         "0 = (2,2) only")
    parser.add_argument("--asd", type=str, required=True, choices=["HF", "HFLF"],
                        help=("ASD model to use. 'HF': high-frequency ASD only (sets f_min = 6 Hz). "
                            "'HFLF': high- and low-frequency ASD (sets f_min = 3 Hz)."),)
    parser.add_argument("--outdir", type=str, required=True,
                        help="Output directory name")
    parser.add_argument("--npool", type=int, default=36,
                        help="Number of parallel processes")
    parser.add_argument("--sampler-preset", type=str, default=None,
                    choices=["gwprop", "augment"],
                    help="Optional nessai settings variant. If omitted, the "
                         "sampler is configured exactly as in the original script.")
    parser.add_argument("--data-dir", type=str, default=None,
                    help="Read pre-generated frequency-domain data from here "
                         "(read-only). Defaults to --outdir.")
    parser.add_argument("--nlive", type=int, default=2500,
                    help="Number of live points. Defaults to 2500")
    args = parser.parse_args()
    
    # Set up a random seed for result reproducibility.
    bilby.core.utils.random.seed(42)

    detectors = args.detectors # either '2L_MisA' or 'Delta'
    # update version in outidr

    logger.info(f"Using bilby from {bilby.__file__}")
    
    # Specify the output directory and the name of the simulation.
    outdir = args.outdir
    label = "BNS"
    bilby.core.utils.setup_logger(outdir=outdir, label=label)
    
    shutil.copy(__file__, pathlib.Path(outdir) / 'launch_script.py')
    
    cosmology = 'Planck18'
    
    injection_parameters = dict(
        mass_1_source = 1.48, #Msun # median of GW170817
        mass_2_source = 1.28, #Msun # median of GW170817
        ra = args.ra, #rad # median of GW170817
        dec = args.dec, #rad # median of GW170817
        theta_jn = args.theta_jn, #rad # 20°, 40°, 60°, 90° in radians
        psi = 1.57, #rad
        phase = 1.57, #rad
        geocent_time = 1187008882.4, #s # GW170817
        luminosity_distance = args.luminosity_distance, #Mpc #### If you change d_L check prior
        chi_1 = 0.0029, # median of GW170817
        chi_2 = 0.0014, # median of GW170817
    )

    # --> TO BE REMOVED
    # update sky position
    #update_sky_position = False
    #if update_sky_position:
    #    sky_positions = pd.read_csv('random_sky_positions.txt', sep="\t")
    #    v = 9
    #    injection_parameters['ra']  = sky_positions['ra'].iloc[v]
    #    injection_parameters['dec'] = sky_positions['dec'].iloc[v]

    # update polarization and phase 
    #update_polarization_and_phase = False
    #if update_polarization_and_phase:
    #    injection_parameters['psi']  = 2.212 # same as in Baral+25 (Table 1)
    #    injection_parameters['phase'] = 5.180 # same as in Baral+25 (Table 1)
    
    
    injection_parameters['mass_ratio'] = bilby.gw.conversion.component_masses_to_mass_ratio(injection_parameters['mass_1_source'], injection_parameters['mass_2_source'])
    
    z = bilby.gw.conversion.luminosity_distance_to_redshift(injection_parameters['luminosity_distance'], cosmology=cosmology)
    logger.info(f"Source injected at redshift = {z:.3f}")
    
    injection_parameters['mass_1'] = injection_parameters['mass_1_source'] * (1 + z)
    injection_parameters['mass_2'] = injection_parameters['mass_2_source'] * (1 + z)
    injection_parameters['total_mass'] = injection_parameters['mass_1'] + injection_parameters['mass_2']
    f_isco = 4_700 / injection_parameters['total_mass']
    logger.info(f"f_{{ISCO}} = {f_isco:.1f} Hz")
    
    injection_parameters['chirp_mass'] = bilby.gw.conversion.component_masses_to_chirp_mass(injection_parameters['mass_1'], injection_parameters['mass_2'])
    
    if args.asd == 'HF':
        minimum_frequency = 6
        little_extra_time = 400
    elif args.asd == 'HFLF':
        minimum_frequency = 3
        little_extra_time = 2048
    maximum_frequency = 4096
    sampling_frequency = maximum_frequency * 2
    reference_frequency = 20
    waveform_approximant = 'IMRPhenomXPHM'
    if args.hom == 1:
        mode_array = [[2,2],[2,1],[3,2],[3,3],[4,4]]
    elif args.hom == 0:
        mode_array = [[2,2]]
    logger.info(f"mode_array = {mode_array}")

    duration = bilby.gw.detector.get_safe_signal_duration(mass_1 = injection_parameters['mass_1'], 
                                                          mass_2 = injection_parameters['mass_2'], 
                                                          a_1 = np.abs(injection_parameters['chi_1']),
                                                          a_2 = np.abs(injection_parameters['chi_2']), 
                                                          tilt_1 = np.arccos(np.sign(injection_parameters['chi_1'])), 
                                                          tilt_2 = np.arccos(np.sign(injection_parameters['chi_2'])), 
                                                          flow=minimum_frequency) + little_extra_time
    logger.info(f"Source duration = {duration} s (incl. {little_extra_time} s padding)")
    
    for key in ['total_mass', 'mass_1', 'mass_1_source', 'mass_2', 'mass_2_source']:
        injection_parameters.pop(key, None)
    
    start_time = injection_parameters["geocent_time"] + 2 - duration
    
    waveform_generator = bilby.gw.WaveformGenerator(
        duration=duration, 
        sampling_frequency=sampling_frequency,
        frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole_individual_modes,
        parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
        waveform_arguments=dict(waveform_approximant=waveform_approximant,
                                reference_frequency=reference_frequency,
                                minimum_frequency=minimum_frequency,
                                mode_array=mode_array))
    
    ### Set up interferometers.  
    ### IFOs
    if detectors == 'Delta':
        ifo_list = ['ET-EMR']
    elif detectors == '2L_MisA':
        ifo_list = ['ET_1L_IT','ET_1L_DE']
    ifos = bilby.gw.detector.InterferometerList(ifo_list)
    data_filenames = []
    data_dir = args.data_dir or outdir
    for ifo in ifos:
        data_filenames.append(f"{data_dir}/{ifo.name}_frequency_domain_data.dat")
        # uncomment to use CoBA High-Frequency PSD
        #ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(psd_file='bilby-x-g/bilby/gw/detector/noise_curves/ET_10_HF_psd.txt')
        if args.asd == 'HFLF':
            ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(
                psd_file=f"psd_et_{int(ifo.length)}km_tf_baseline.txt")
    frequencies = waveform_generator.frequency_array
    
    if all(os.path.exists(f) for f in data_filenames):

        for data_filename, ifo in zip(data_filenames, ifos):
            logger.info(f"Reading data for {ifo.name} from {data_filename}")
            data = pd.read_csv(data_filename, sep = ' ', names = ['f', 'real_h(f)', 'imag_h(f)'], skiprows=1)
            strain = data['real_h(f)'] + 1j * data['imag_h(f)']
            ifo.set_strain_data_from_frequency_domain_strain(
                strain,
                start_time=start_time,
                frequency_array=frequencies
                )
    else:
        
        idxs_above_minimum_frequency = frequencies > (minimum_frequency - (frequencies[1] - frequencies[0]))
        freqs = frequencies[idxs_above_minimum_frequency]
        
        converted_injection_parameters, _ = waveform_generator.parameter_conversion(injection_parameters)
        logger.info(f"Generating waveform with injection parameters = {converted_injection_parameters}")
        waveform_polarizations = waveform_generator.frequency_domain_strain(converted_injection_parameters) 
        waveform_polarizations_reduced = {}

        for key in waveform_polarizations.keys():
            waveform_polarizations_reduced[key] = {}
            waveform_polarizations_reduced[key]['plus'] = waveform_polarizations[key]['plus'][idxs_above_minimum_frequency]
            waveform_polarizations_reduced[key]['cross'] = waveform_polarizations[key]['cross'][idxs_above_minimum_frequency]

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

        logger.info("Saving data")
        ifos.save_data(outdir)

    network_snr = 0
    for ifo in ifos:
        
        ifo.minimum_frequency = minimum_frequency
        ifo.maximum_frequency = maximum_frequency
    
        snr = ifo.optimal_snr_squared(signal=ifo.frequency_domain_strain)
        snr = np.sqrt(snr.real)
        logger.info(f"Injected optimal SNR in {ifo.name} is {snr:.1f}.")
        network_snr += snr**2

        plot_data_file = f"{outdir}/{ifo.name}_{label}_frequency_domain_data.png"
        if not os.path.exists(plot_data_file):
            if args.asd == 'HF':
                ifo.plot_data(signal=ifo.frequency_domain_strain, outdir=outdir, label=label)
            elif args.asd == 'HFLF':
                logger.info(f"Skipping data plot for {ifo.name}: "
                    f"{len(frequencies):,} frequency points is too many to render")
        
    logger.info(f"Network optimal SNR is {np.sqrt(network_snr):.1f}.")
    
    ### Priors
    priors = bilby.gw.prior.BBHPriorDict(aligned_spin=True)
    for key in ["mass_1", "mass_2"]: #, "lambda_1", "lambda_2"]: We are not including tides
        priors.pop(key)
        
    chirp_mass_min = injection_parameters["chirp_mass"] - 0.001
    chirp_mass_max = injection_parameters["chirp_mass"] + 0.001
    
    priors["chirp_mass"] = bilby.core.prior.Uniform(name='chirp_mass', minimum=chirp_mass_min, maximum=chirp_mass_max, unit = r'M$_\odot$')
    priors["mass_ratio"] = bilby.core.prior.Uniform(name='mass_ratio', minimum=0.5, maximum=1)
    priors["luminosity_distance"] = bilby.gw.prior.UniformSourceFrame(minimum=25, maximum=4000.0, cosmology=cosmology,
                                                                      name='luminosity_distance', latex_label=r'$D_\mathrm{L}$',
                                                                      unit='Mpc', boundary=None)
    
    priors["chi_1"] = bilby.gw.prior.AlignedSpin(name='chi_1', a_prior=bilby.core.prior.Uniform(minimum=0, maximum=0.05))
    priors["chi_2"] = bilby.gw.prior.AlignedSpin(name='chi_2', a_prior=bilby.core.prior.Uniform(minimum=0, maximum=0.05))

    priors['geocent_time'] = bilby.core.prior.Uniform(minimum=injection_parameters['geocent_time'] - 0.1,
                                                      maximum=injection_parameters['geocent_time'] + 0.1,
                                                      name='geocent_time', latex_label=r'$t_{\mathrm{geocent}}$', unit='$s$')
    priors['fiducial'] = 0 #If fiducial=0, waveform evaluated at waveform_kwargs[“frequency_bin_edges”] is returned.

    logger.info(f'validate_prior = {priors.validate_prior(duration, minimum_frequency)}')
    
    waveform_generator_RB = bilby.gw.WaveformGenerator(
        duration=duration, 
        sampling_frequency=sampling_frequency,
        frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole_relative_binning_individual_modes,
        parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
        waveform_arguments=dict(waveform_approximant=waveform_approximant,
                                reference_frequency=reference_frequency,
                                minimum_frequency=minimum_frequency, 
                                mode_array=mode_array))
    
    # set up likelihood
    path_to_likelihood = os.path.join(outdir, f"likelihood_{label}.pickle")
    if not os.path.exists(path_to_likelihood):    
        likelihood_RB = bilby.gw.likelihood.RelativeBinningGravitationalWaveTransientNextGenerationModebyMode(
            interferometers=ifos, 
            waveform_generator=waveform_generator_RB, 
            priors=priors,
            distance_marginalization=False,
            phase_marginalization=False, 
            time_reference = 'geocent',
            chi=1,
            epsilon=0.05,
            fiducial_parameters=injection_parameters,
            earth_rotation_time_delay = args.earth,
            earth_rotation_beam_patterns = args.earth,
            finite_size = args.fsr,
        )
        #pickle.dump(likelihood_RB, open(path_to_likelihood, "wb"))
    else:
        likelihood_RB = pickle.load(open(path_to_likelihood, "rb"))
        logger.info("Loaded pickled likelihood")
    
    npool = args.npool

    sampler_kwargs = {}
    if args.sampler_preset == "gwprop":
        sampler_kwargs = dict(flow_proposal_class="gwflowproposal", reset_flow=8)
    elif args.sampler_preset == "augment":
        sampler_kwargs = dict(flow_proposal_class="augmentedflowproposal",
                              augment_dims=2, reset_flow=8)
    
    # sampling
    result = bilby.run_sampler(
        likelihood=likelihood_RB, 
        priors=priors, 
        sampler='nessai', 
        nlive=args.nlive, 
        npool=npool,
        injection_parameters=injection_parameters,
        outdir=outdir, 
        label=label,
        result_class=bilby.gw.result.CBCResult,
        conversion_function=bilby.gw.conversion.generate_all_bbh_parameters,
        **sampler_kwargs)
    
    ### Make some plots
    # Make a corner plot.
    result.plot_corner(priors=priors)
    
    # Make a sky map
    result.plot_skymap(maxpts=2_000, jobs=5)

    save_path = f"{outdir}/{label}_reweight_result_subset.json"
    if os.path.exists(save_path):
        logger.info(f"Reweight result already exists at {save_path}, skipping exact likelihood evaluation.")
    else:
        ### Tests
        logger.info(f"Evaluating correct likelihood for a subset of posterior samples")

        def _init_worker():
            global _likelihood
            ifos = bilby.gw.detector.InterferometerList(ifo_list)
            for data_filename, ifo in zip(data_filenames, ifos):
                data = pd.read_csv(data_filename, sep = ' ', names = ['f', 'real_h(f)', 'imag_h(f)'], skiprows=1)
                strain = data['real_h(f)'] + 1j * data['imag_h(f)']
                if args.asd == 'HFLF':
                    ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(
                        psd_file=f"psd_et_{int(ifo.length)}km_tf_baseline.txt")
                ifo.set_strain_data_from_frequency_domain_strain(
                    strain,
                    start_time=start_time,
                    frequency_array=frequencies
                    )
                ifo.minimum_frequency = minimum_frequency
                ifo.maximum_frequency = maximum_frequency
        
            wfg = bilby.gw.WaveformGenerator(
                duration=duration,
                sampling_frequency=sampling_frequency,
                frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole_individual_modes,
                parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
                waveform_arguments=dict(
                    waveform_approximant=waveform_approximant,
                    reference_frequency=reference_frequency,
                    minimum_frequency=minimum_frequency,
                    mode_array=mode_array
                )
            )
            _likelihood = bilby.gw.likelihood.GravitationalWaveTransientNextGeneration(
                interferometers=ifos,
                waveform_generator=wfg,
                priors=priors,
                distance_marginalization=False,
                phase_marginalization=False,
                time_reference='geocent',
                earth_rotation_time_delay=args.earth,
                earth_rotation_beam_patterns=args.earth,
                finite_size=args.fsr,
            )
    
        def _eval_one(params):
            global _likelihood
            converted, _ = _likelihood.waveform_generator.parameter_conversion(params)
            _likelihood.parameters.update(deepcopy(converted))
            return _likelihood.log_likelihood()
        
        result_subset = deepcopy(result)
        result_subset.posterior = result.posterior.sample(n=500, random_state=42).reset_index(drop=True)
        param_records = result_subset.posterior.to_dict(orient="records")
        n = len(param_records)

        cache_dir = os.path.join(outdir, "reweight_cache")
        os.makedirs(cache_dir, exist_ok=True)

        def _cache_path(i):
            return os.path.join(cache_dir, f"lnl_{i:05d}.npy")

        def _eval_and_cache(task):
            i, params = task
            cp = _cache_path(i)
            if os.path.exists(cp):
                return i
            lnl = _eval_one(params)
            tmp = f"{cp}.tmp.{os.getpid()}"
            with open(tmp, "wb") as fh:
                np.save(fh, np.asarray(lnl, dtype=float))
            os.replace(tmp, cp)
            return i

        tasks = list(enumerate(param_records))
        done = set()
        for p in glob.glob(os.path.join(cache_dir, "lnl_*.npy")):
            try:
                done.add(int(os.path.basename(p)[4:-4]))
            except ValueError:
                pass
        todo = [t for t in tasks if t[0] not in done]
        logger.info(f"Reweight resume: {len(done)}/{n} already cached, {len(todo)} to compute")
    
        processes = 6 if args.asd == 'HF' else 1
        if todo:
            with multiprocessing.Pool(processes=processes, initializer=_init_worker) as pool:
                for _ in tqdm(pool.imap_unordered(_eval_and_cache, todo, chunksize=1),
                              total=n, initial=len(done), desc="Computing likelihoods"):
                    pass
        
        cached = [i for i, _ in tasks if os.path.exists(_cache_path(i))]
        if len(cached) < n:
            logger.warning(f"Only {len(cached)}/{n} evaluations cached - interrupted again. "
                           f"Re-run to finish; not writing {save_path} yet.")
        else:
            new_lnl = np.array([float(np.load(_cache_path(i))) for i in range(n)])
            result_subset.posterior['log_likelihood_new'] = new_lnl
            result_subset.save_to_file(filename=save_path)
            logger.info(f"Samples saved to {save_path}.")
            for i in range(n):
                os.remove(_cache_path(i))