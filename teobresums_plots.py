import sys
sys.path.insert(0, "/data03/santoliquido/BNSs_with_ETs/GIOTTO/Python") 

from teobresums_wrapper import convert_to_teob_params, teobresums_spa_bilby_wrapper
import bilby
import numpy as np
from matplotlib import ticker

def effect_comparison_plot():
    
    # from bilby.gw.prior import PriorDict
    import matplotlib.pyplot as plt 
    # Set global Matplotlib settings for a clean look without grids
    # Set matplotlib to render LaTeX fonts
    font_value = 15
    plt.rcParams.update({
        "mathtext.fontset" : "stix",
        "font.family" : "STIXGeneral",
        #"text.usetex": "true",
        "axes.labelsize": font_value ,           # Font size for axis labels
        "axes.titlesize": font_value ,           # Font size for titles
        "font.size": font_value ,                # General font size
        "legend.fontsize": font_value / 1.3,          # Font size for legend
        "xtick.labelsize": font_value ,          # Font size for x-axis ticks
        "ytick.labelsize": font_value ,          # Font size for y-axis ticks
    })

    colors = {
        'psd': 'black',
        'full': 'darkblue',
        'lwa': '#CC79A7',
        'noearth': '#8B1E3F',
        '22': "#007A5E",
    }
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

    
    minimum_frequency = 6.
    maximum_frequency = 4096
    sampling_frequency = maximum_frequency * 2
    waveform_approximant = 'TEOBResumSPA'
    #waveform_approximant = 'IMRPhenomXPHM'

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


    litle_extra_time = 60
    duration = bilby.gw.detector.get_safe_signal_duration(mass_1 = 1.48, 
                                                          mass_2 = 1.28, 
                                                          a_1 = 0.,
                                                          a_2 = 0., 
                                                          tilt_1 = 0., 
                                                          tilt_2 =0., 
                                                          flow=minimum_frequency) + litle_extra_time
    logger.info(f"Source duration = {duration} s + {litle_extra_time} s")
    
    # for key in ['total_mass', 'mass_1', 'mass_1_source', 'mass_2', 'mass_2_source']:
    #     injection_parameters.pop(key, None)
    
    start_time = 0.

    if waveform_approximant=='TEOBResumSPA':
        #mode_array = [[2,2],[2,1],[3,1],[3,2],[3,3],[4,4]]
        mode_array = [[2,2],[2,1],[3,2],[3,3],[4,4]]
        reference_frequency = 5.
        waveform_generator = bilby.gw.WaveformGenerator(
            duration=duration, 
             sampling_frequency=sampling_frequency,
             frequency_domain_source_model=teobresums_spa_bilby_wrapper,
             parameter_conversion=convert_to_teob_params,
            waveform_arguments=dict(waveform_approximant=waveform_approximant,
                                    reference_frequency=reference_frequency,
                                    minimum_frequency=minimum_frequency,
                                    mode_array=mode_array))


    elif waveform_approximant=='IMRPhenomXPHM':
        mode_array = [[2,2],[2,1],[3,2],[3,3],[4,4]]
        reference_frequency = 20.
        waveform_generator = bilby.gw.WaveformGenerator(
            duration=duration, 
             sampling_frequency=sampling_frequency,
             frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole_individual_modes,
             parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
             waveform_arguments=dict(waveform_approximant=waveform_approximant,
                                     reference_frequency=reference_frequency,
                                     minimum_frequency=minimum_frequency,
                                     mode_array=mode_array))

    freqs = np.sort(np.unique(
        np.concatenate((
            np.geomspace(5, 4096, num=20000),
            np.linspace(20, 20.05, num=1000),
            np.linspace(50, 50.5, num=1000),
        ))
    ))
    waveform_generator.frequency_array = freqs
    
    injection_parameters = dict(
        mass_1_source = 1.48, #Msun # median of GW170817
        mass_2_source = 1.28, #Msun # median of GW170817
        ra = 3.44616, #rad # median of GW170817
        dec = -0.408084, #rad # median of GW170817
        theta_jn = 0.3490658503988659, #rad
        psi = 1.57, #rad
        phase = 1.57, #rad
        geocent_time = 1187008882.4, #s # GW170817
        luminosity_distance = 600., #Mpc
        chi_1 = 0.0029, # median of GW170817
        chi_2 = 0.0014, # median of GW170817
    )

    if waveform_approximant == 'TEOBResumSPA':
        injection_parameters['lambda_1'] = 0.
        injection_parameters['lambda_2'] = 0.
        #injection_parameters['lambda_1'] = 300.
        #injection_parameters['lambda_2'] = 300.
    
    injection_parameters['mass_ratio'] = bilby.gw.conversion.component_masses_to_mass_ratio(injection_parameters['mass_1_source'], injection_parameters['mass_2_source'])
    
    z = bilby.gw.conversion.luminosity_distance_to_redshift(injection_parameters['luminosity_distance'], cosmology=cosmology)
    logger.info(f"Source injected at redshift = {z:.3f}")
    
    injection_parameters['mass_1'] = injection_parameters['mass_1_source'] * (1 + z)
    injection_parameters['mass_2'] = injection_parameters['mass_2_source'] * (1 + z)
    injection_parameters['total_mass'] = injection_parameters['mass_1'] + injection_parameters['mass_2']
    f_isco = 4_700 / injection_parameters['total_mass']
    logger.info(f"f_{{ISCO}} = {f_isco:.1f} Hz")
    
    injection_parameters['chirp_mass'] = bilby.gw.conversion.component_masses_to_chirp_mass(injection_parameters['mass_1'], injection_parameters['mass_2'])

    
    strain = waveform_generator.frequency_domain_strain(injection_parameters)
    # plt.plot(waveform_generator.frequency_array, abs(strain['plus']), label='bilby hp')
    # plt.plot(waveform_generator.frequency_array, abs(strain['cross']), label='bilby hc')
    
    # plt.legend()
    
    # plt.show()
    # freqs = frequencies

    converted_injection_parameters, _ = waveform_generator.parameter_conversion(injection_parameters)
    logger.info(f"Generating waveform with injection parameters = {converted_injection_parameters}")
    waveform_polarizations = waveform_generator.frequency_domain_strain(converted_injection_parameters) 

    waveform_generator.waveform_arguments['mode_array'] = [[2, 2]]
    waveform_polarizations_22 = waveform_generator.frequency_domain_strain(converted_injection_parameters)

    # waveform_polarizations_reduced = {}

    ### Set up interferometers.  
    ### IFOs
    detectors = '2L_MisA'
    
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
        
        ax.set_xscale('log')
        ax.set_yscale('log')
        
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
        if detectors == '2L_MisA':
            label_psd = 'ET-HF 15 km sensitivity'
        elif detectors == 'Delta':
            label_psd = 'ET-HF 10 km sensitivity'
        ax.plot(freqs,
            ifo.amplitude_spectral_density_array * np.sqrt(freqs),
            color=colors['psd'], lw=1.0, label=label_psd)
    
        # ifo.set_strain_data_from_frequency_domain_strain(
        #     h, start_time=start_time, frequency_array=freqs
        # )
        
        f_idx = np.searchsorted(freqs, 320)
        mean = 2 * abs(h_full[f_idx]) * freqs[f_idx]

        ax_inset = ax.inset_axes(
            [0.75, 2/3, 0.25, 1/3],
            xlim=(300, 320), ylim=(mean*0.97, mean*1.12),
            xticklabels=[],
        )
        f_idx = np.searchsorted(freqs, 20)
        mean = 2 * abs(h_full[f_idx]) * freqs[f_idx]

        ax_inset_2 = ax.inset_axes(
            [0.05, 2/3, 0.25, 1/3],
            xlim=(20, 20.03), ylim=(mean*0.97, mean*1.05),
            xticklabels=[],
        )

        f_idx = np.searchsorted(freqs, 50)
        mean = 2 * abs(h_full[f_idx]) * freqs[f_idx]
        
        ax_inset_3 = ax.inset_axes(
            [0.4, 2/3, 0.25, 1/3],
            xlim=(50, 50.2), ylim=(mean*0.97, mean*1.04),
            xticklabels=[],
        )

        for axs in [ax_inset, ax_inset_2, ax_inset_3]:
            axs.set_xticks([], minor=True)
            axs.set_xticks([], minor=False)

        indicator = ax.indicate_inset_zoom(ax_inset, edgecolor="black")
        indicator_2 = ax.indicate_inset_zoom(ax_inset_2, edgecolor="black")
        indicator_3 = ax.indicate_inset_zoom(ax_inset_3, edgecolor="black")

        # 0: lower left
        # 1: upper left
        # 2: lower right
        # 3: upper right
        
        for i, conn in enumerate(indicator.connectors):
            if i == 1 or i == 2:
                conn.set_visible(True)
            else:
                conn.set_visible(False)

        for i, conn in enumerate(indicator_2.connectors):
            if i == 0 or i == 2:
                conn.set_visible(True)
            else:
                conn.set_visible(False)

        for i, conn in enumerate(indicator_3.connectors):
            if i == 1 or i == 2:
                conn.set_visible(True)
            else:
                conn.set_visible(False)

        for axs in [ax, ax_inset, ax_inset_2, ax_inset_3]:
        
            axs.plot(freqs,
                        2 * abs(h_full) * freqs,
                        color=colors['full'],
                        label='Full physical signal',
                        lw=3,
                        zorder=2)

        h_norot = ifo.get_detector_response_for_frequency_dependent_antenna_response(
            waveform_polarizations = waveform_polarizations,
            parameters = converted_injection_parameters,
            start_time = start_time,
            frequencies = freqs,
            earth_rotation_time_delay=False,
            earth_rotation_beam_patterns=False,
            finite_size=True) 
    

        for axs in [ax, ax_inset, ax_inset_2, ax_inset_3]: 
            axs.plot(freqs,
                        2 * abs(h_norot) * freqs,
                        color=colors['noearth'],
                        ls=':',
                        lw=1,
                        label='No Earth rotation',
                        zorder=4)
        deph2 = np.unwrap(np.angle(h_norot/h_full)[::-1])[::-1]
        ax_phase.semilogx(freqs,
                    np.rad2deg(deph2),
                    color=colors['noearth'],
                    ls=':',
                    lw=1,
                    zorder=4,
                    label='No Earth rotation')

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
        for axs in [ax, ax_inset, ax_inset_2, ax_inset_3]:
            axs.plot(freqs,
                        2 * abs(h_lwa) * freqs,
                        color=colors['lwa'],
                        lw=1,
                        zorder=3,
                        label='LWA')
            
        deph = np.unwrap(np.angle(h_lwa/h_full)[::-1])[::-1]
        ax_phase.semilogx(freqs,
                    np.rad2deg(deph),
                    color=colors['lwa'],
                    lw=1,
                    label='LWA',
                    zorder = 3)

        h_22 = ifo.get_detector_response_for_frequency_dependent_antenna_response(
            waveform_polarizations = waveform_polarizations_22,
            parameters = converted_injection_parameters,
            start_time = start_time,
            frequencies = freqs,
            earth_rotation_time_delay=True,
            earth_rotation_beam_patterns=True,
            finite_size=True) 

        for axs in [ax, ax_inset, ax_inset_2, ax_inset_3]:
            axs.plot(freqs,
                        2 * abs(h_22) * freqs,
                        color=colors['22'],
                        ls='-.',
                        label='$\ell = 2$ modes only')
            
        deph3 = np.unwrap(np.angle(h_22/h_full)[::-1])[::-1]
        print(f'average dephasing for 22 mode = {np.average(np.rad2deg(deph3))}')
        ax_phase.semilogx(freqs,
                    np.rad2deg(deph3) - np.average(np.rad2deg(deph3)),
                    color=colors['22'],
                    ls = '-.',      
                    label='$\ell = 2$ modes only')

        for axs in [ax_inset, ax_inset_2, ax_inset_3]:
            axs.set_xticks([], minor=True)
            axs.set_xticks([], minor=False)
            axs.yaxis.set_major_locator(ticker.MaxNLocator(3))
            axs.tick_params(axis='y', labelsize=7)
            sf = ticker.ScalarFormatter(useMathText=True)
            sf.set_powerlimits((0, 0))          # force the ×10^n offset factoring
            axs.yaxis.set_major_formatter(sf)
            axs.yaxis.get_offset_text().set_fontsize(7)
        
        # deph3 = np.unwrap(np.angle(h_22/h_full)) % (2*np.pi)
        # ax_phase.semilogx(freqs,
        #             np.rad2deg(deph3),
        #             color=colors['22'],
        #             ls='-.',
        #             label='$\ell m = 22$ only')


        ax_phase.set_ylabel('Dephasing [deg]')
        ax_phase.set_ylim(-20, 20)

        if ifo.name == 'ET_1L_IT':
            title = '1L IT'
        else:
            title = ifo.name
        ax.set_title(title)
        ax.grid(False)
        ax.set_ylabel(r'Characteristic strain')
        ax_phase.set_xlabel(r'Frequency [Hz]')
        ax.legend(loc='lower left', ncols = 2)
        ax_phase.legend(loc='upper left', ncols = 3)
        fig.tight_layout()
        ax.set_xlim(5, freqs[-1])
        ax.set_ylim(2e-24, 2e-21)
        fig.align_ylabels([ax, ax_phase])
    

        plt.savefig(f'{outdir}/{ifo.name}.png', dpi=300)
        # plt.show()
        plt.close()

if __name__ == '__main__':

    effect_comparison_plot()