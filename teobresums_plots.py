"""Notes on TEOBResumS installation:

- Clone the repository from https://git.ligo.org/waveforms/software/teobresums/
- Checkout the branch LVK-Dali
- Within the Python folder, run pip install .

"""

from teobresums_wrapper import convert_to_teob_params, teobresums_spa_bilby_wrapper
import bilby
import numpy as np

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
        [2,1], 
        [3,2],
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

    effect_comparison_plot()