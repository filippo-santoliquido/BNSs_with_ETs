#!/usr/bin/env python
# coding: utf-8

# In[1]:


import warnings
warnings.filterwarnings("ignore", "Wswiglal-redir-stdio")
import bilby
import matplotlib.pyplot as plt
from matplotlib import rcParams
import numpy as np
from bilby.gw.utils import asd_from_freq_series
from bilby.core.utils import infft, safe_save_figure
from tqdm import tqdm
import os


# In[2]:


from matplotlib_inline.backend_inline import set_matplotlib_formats
# Enable retina display output in Jupyter
set_matplotlib_formats("retina")

font_value = 20

# Set global Matplotlib settings for a clean look without grids
plt.rcParams['axes.grid'] = False      # Disable grid lines for all axes
plt.rcParams['grid.color'] = 'none'    # Just in case, ensure grid color is invisible
# Set matplotlib to render LaTeX fonts
plt.rcParams.update({
    "mathtext.fontset" : "stix",
    "font.family" : "STIXGeneral",
    "axes.labelsize": font_value ,           # Font size for axis labels
    "axes.titlesize": font_value ,           # Font size for titles
    "font.size": font_value ,                # General font size
    "legend.fontsize": font_value ,          # Font size for legend
    "xtick.labelsize": font_value ,          # Font size for x-axis ticks
    "ytick.labelsize": font_value ,          # Font size for y-axis ticks
})


# In[3]:


ifos = bilby.gw.detector.InterferometerList(['ET-delta'])

interferometer = ifos[0]


# In[4]:


level=0.9
n_samples=100
save=True
format='png'

start_time=None, 
end_time=None


# In[5]:


# load samples

outdir = "ET_Delta"
label = "BNS"

result_file = f'{outdir}/{label}_result.json'
result = bilby.core.result.read_in_result(result_file)



# In[6]:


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
    fiducial=1
)


# In[7]:


interferometer.sampling_frequency=result.meta_data['likelihood']['sampling_frequency']
interferometer.duration=result.meta_data['likelihood']['duration']
interferometer.start_time=result.meta_data['likelihood']['start_time']
interferometer.minimum_frequency=result.meta_data['likelihood']['waveform_arguments']['minimum_frequency']


# In[ ]:





# In[8]:


DATA_COLOR = "#ff7f0e"
WAVEFORM_COLOR = "#1f77b4"
INJECTION_COLOR = "#000000"
    
print("Generating waveform figure for {}".format(interferometer.name))

samples = result.posterior.sample(n_samples, replace=False)

start_time = - 0.1
start_time = injection_parameters['geocent_time'] + start_time
end_time = 0.01
end_time = injection_parameters['geocent_time'] + end_time

time_idxs = (
    (interferometer.time_array >= start_time) &
    (interferometer.time_array <= end_time)
)

frequencies = interferometer.frequency_array
idxs_above_minimum_frequency = frequencies > (result.meta_data['likelihood']['waveform_arguments']['minimum_frequency'] - (frequencies[1] - frequencies[0]))
frequency_idxs = np.where(idxs_above_minimum_frequency)[0]
freqs = frequencies[idxs_above_minimum_frequency]

frequency_idxs = frequency_idxs[::max(1, len(frequency_idxs) // 4000)]
print("Downsampling frequency mask to {} values".format(len(frequency_idxs)))

plot_times = interferometer.time_array[time_idxs]
plot_times -= interferometer.strain_data.start_time
start_time -= interferometer.strain_data.start_time
end_time -= interferometer.strain_data.start_time

plot_frequencies = interferometer.frequency_array[frequency_idxs]


# In[9]:


#interferometer.time_array


# In[10]:


#time_idxs


# In[ ]:





# In[11]:


waveform_generator = result.meta_data['likelihood']['waveform_generator_class'](
            duration=result.meta_data['likelihood']['duration'], 
            sampling_frequency=result.meta_data['likelihood']['sampling_frequency'],
            start_time=result.meta_data['likelihood']['start_time'],
            frequency_domain_source_model=result.meta_data['likelihood']['frequency_domain_source_model'],
            time_domain_source_model=result.meta_data['likelihood']['time_domain_source_model'],
            parameter_conversion=result.meta_data['likelihood']['parameter_conversion'],
            waveform_arguments=result.meta_data['likelihood']['waveform_arguments']
            )


# In[12]:


converted_injection_parameters, _ = waveform_generator.parameter_conversion(injection_parameters)
waveform_polarizations = waveform_generator.frequency_domain_strain(converted_injection_parameters) 
waveform_polarizations_reduced = {}

for key in waveform_polarizations.keys():
    waveform_polarizations_reduced[key] = {}
    waveform_polarizations_reduced[key]['plus'] = waveform_polarizations[key]['plus'][idxs_above_minimum_frequency]
    waveform_polarizations_reduced[key]['cross'] = waveform_polarizations[key]['cross'][idxs_above_minimum_frequency]

network_snr = 0

h_inj = np.zeros_like(waveform_generator.frequency_array, dtype=complex)
# you need to do the following because here https://github.com/bilby-dev/bilby/blob/cde65c51c01b2215b30ceda7bd709bd0264e6538/bilby/gw/detector/interferometer.py#L493 .inject_signal uses by default .get_detector_response
h_inj[idxs_above_minimum_frequency] = interferometer.get_detector_response_for_frequency_dependent_antenna_response(
    waveform_polarizations = waveform_polarizations_reduced,
    parameters = converted_injection_parameters,
    start_time = result.meta_data['likelihood']['start_time'],
    frequencies = freqs,
    earth_rotation_time_delay=True,
    earth_rotation_beam_patterns=True,
    finite_size=True)

interferometer.set_strain_data_from_frequency_domain_strain(
        h_inj, start_time=result.meta_data['likelihood']['start_time'], frequency_array=interferometer.frequency_array
)


# In[ ]:





# In[13]:


old_font_size = rcParams["font.size"]
rcParams["font.size"] = 20
fig, axs = plt.subplots(
            2, 1,
            gridspec_kw=dict(height_ratios=[1.5, 1]),
            figsize=(16, 12.5))


axs[0].loglog(
    plot_frequencies,
    asd_from_freq_series(
        interferometer.frequency_domain_strain[frequency_idxs],
        1 / interferometer.strain_data.duration),
    color=DATA_COLOR, label='Data', alpha=0.3)
axs[0].loglog(
    plot_frequencies,
    interferometer.amplitude_spectral_density_array[frequency_idxs],
    color=DATA_COLOR, label='ASD')
axs[1].plot(
    plot_times, interferometer.whitened_time_domain_strain[time_idxs],
    color=DATA_COLOR, alpha=0.3)

print('Plotted interferometer data.')


save_path_fd = f'{outdir}/{label}_{interferometer.name}_fd_waveforms.npy'
save_path_td = f'{outdir}/{label}_{interferometer.name}_td_waveforms.npy'

# Check if already computed and saved
if os.path.exists(save_path_fd) and os.path.exists(save_path_td):
    print("Loading existing waveforms...")
    fd_waveforms = list(np.load(save_path_fd, allow_pickle=True))
    td_waveforms = list(np.load(save_path_td, allow_pickle=True))
else:
    print("Computing waveforms...")
    
    fd_waveforms = list()
    td_waveforms = list()
    for params in tqdm(samples.to_dict(orient="records")):
    
        params['fiducial'] = 1
        converted_params, _ = waveform_generator.parameter_conversion(params)
        wf_pols = waveform_generator.frequency_domain_strain(converted_params) 
        waveform_polarizations_reduced = {}
        for key in waveform_polarizations.keys():
            waveform_polarizations_reduced[key] = {}
            waveform_polarizations_reduced[key]['plus'] = waveform_polarizations[key]['plus'][idxs_above_minimum_frequency]
            waveform_polarizations_reduced[key]['cross'] = waveform_polarizations[key]['cross'][idxs_above_minimum_frequency]
    
        h = np.zeros_like(waveform_generator.frequency_array, dtype=complex)
        h[idxs_above_minimum_frequency] = interferometer.get_detector_response_for_frequency_dependent_antenna_response(
            waveform_polarizations = waveform_polarizations_reduced,
            parameters = converted_params,
            start_time = result.meta_data['likelihood']['start_time'],
            frequencies = freqs,
            earth_rotation_time_delay=True,
            earth_rotation_beam_patterns=True,
            finite_size=True)
    
        fd_waveform = h
        fd_waveforms.append(fd_waveform[frequency_idxs])
        whitened_fd_waveform = interferometer.whiten_frequency_series(fd_waveform)
        td_waveform = interferometer.get_whitened_time_series_from_whitened_frequency_series(
            whitened_fd_waveform
        )[time_idxs]
        td_waveforms.append(td_waveform)
    
    # Save for next time
    np.save(save_path_fd, np.array(fd_waveforms, dtype=object))
    np.save(save_path_td, np.array(td_waveforms, dtype=object))
    print("Waveforms saved.")

fd_waveforms = asd_from_freq_series(
    fd_waveforms,
    1 / interferometer.strain_data.duration)
td_waveforms = np.array(td_waveforms)

delta = (1 + level) / 2
upper_percentile = delta * 100
lower_percentile = (1 - delta) * 100
print(f'Plotting posterior between the {lower_percentile:.2f} and {upper_percentile:.2f} percentiles')



lower_limit = np.mean(fd_waveforms, axis=0)[0] / 1e3
axs[0].loglog(
    plot_frequencies,
    np.mean(fd_waveforms, axis=0), color=WAVEFORM_COLOR, label='Mean reconstructed')
axs[0].fill_between(
    plot_frequencies,
    np.percentile(fd_waveforms, lower_percentile, axis=0),
    np.percentile(fd_waveforms, upper_percentile, axis=0),
    color=WAVEFORM_COLOR,
    label=r'{}% credible interval'.format(int(upper_percentile - lower_percentile)),
    alpha=0.3)
axs[1].plot(
    plot_times, np.mean(td_waveforms, axis=0),
    color=WAVEFORM_COLOR)
axs[1].fill_between(
    plot_times, np.percentile(
        td_waveforms, lower_percentile, axis=0),
    np.percentile(td_waveforms, upper_percentile, axis=0),
    color=WAVEFORM_COLOR,
    alpha=0.3)

if injection_parameters is not None:

    ht_inj_det = infft(
        h_inj * np.sqrt(2. / interferometer.sampling_frequency) /
        interferometer.amplitude_spectral_density_array,
        interferometer.sampling_frequency)[time_idxs]

    axs[0].loglog(
        plot_frequencies,
        asd_from_freq_series(
            h[frequency_idxs],
            1 / interferometer.strain_data.duration),
        color=INJECTION_COLOR, label='Injection', linestyle=':')
    axs[1].plot(
        plot_times, ht_inj_det,
        color=INJECTION_COLOR, linestyle=':')
    print('Plotted injection.')


f_domain_x_label = "$f \, [\\mathrm{Hz}]$"
f_domain_y_label = "$\\mathrm{ASD} \\left[\\mathrm{Hz}^{-1/2}\\right]$"
t_domain_x_label = "$t - t_{\mathrm{start}} \, [s]$"
t_domain_y_label = "Whitened Strain"

axs[0].set_xlim(interferometer.minimum_frequency,
                interferometer.maximum_frequency)
axs[1].set_xlim(start_time, end_time)
axs[0].set_ylim(lower_limit)
axs[0].set_xlabel(f_domain_x_label)
axs[0].set_ylabel(f_domain_y_label)
axs[1].set_xlabel(t_domain_x_label)
axs[1].set_ylabel(t_domain_y_label)
axs[0].legend(loc='lower left', ncol=2)

filename = f'{outdir}/{label}_{interferometer.name}_waveform.{format}'


plt.tight_layout()
safe_save_figure(fig=fig, filename=filename,format=format, dpi=600)
plt.show()
plt.close()
print("Waveform figure saved to {}".format(filename))
            


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




