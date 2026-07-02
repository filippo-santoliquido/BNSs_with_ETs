"""
3 x 3 figure comparing arrival-time posteriors for ET Delta vs 2L (MisA) BNS runs.

Columns  -> runs (versions)
Row 1    -> geocentric-time posterior: 2L (darkblue) vs Delta (darkorange)
Row 2    -> time at the two 2L detectors (blue scale)
Row 3    -> time at the three Delta detectors (orange scale)
2L and Delta are on separate rows because their time scales differ strongly.
"""

import numpy as np
import matplotlib.pyplot as plt
import bilby

font_value = 20
# Set global Matplotlib settings for a clean look without grids
plt.rcParams['axes.grid'] = False      # Disable grid lines for all axes
plt.rcParams['grid.color'] = 'none'    # Just in case, ensure grid color is invisible
# Set matplotlib to render LaTeX fonts
plt.rcParams.update({
    "mathtext.fontset": "stix",
    "font.family": "STIXGeneral",
    "axes.labelsize": font_value,            # Font size for axis labels
    "axes.titlesize": font_value,            # Font size for titles
    "font.size": font_value,                 # General font size
    "legend.fontsize": font_value,           # Font size for legend
    "xtick.labelsize": font_value,           # Font size for x-axis ticks
    "ytick.labelsize": font_value,           # Font size for y-axis ticks
})

# ----------------------------- user settings -----------------------------
versions      = [6, 45, 4]
column_titles = ['Figure 1 (top)', 'Figure 3 (j)', 'Figure 4']

# One entry per configuration loaded in every column.
#   Delta    -> ET_Delta_v{version}/BNS_result.json
#   2L MisA  -> ET_2L_MisA_v{version}/BNS_result.json   (adjust 'prefix' if different)
# det_labels must match (in order) the number of detectors returned by ifo_names.
configs = {
    '2L MisA': dict(prefix='ET_2L_MisA', geo_color='darkblue',   cmap='Blues',
                    ifo_names=['ET_1L_IT', 'ET_1L_DE'],
                    geo_label=r'2L',        det_labels=['1L IT', '1L DE']),
    'Delta':   dict(prefix='ET_Delta',   geo_color='darkorange', cmap='Oranges',
                    ifo_names=['ET-EMR'],
                    geo_label=r'$\Delta$',  det_labels=['EMR-1', 'EMR-2', 'EMR-3']),
}
det_row_order = ['2L MisA', 'Delta']   # row 2, row 3

n_bins       = 50
subtract_ref = True          # subtract a per-column reference GPS time; x-axis in ms
outfile      = 'time_posteriors_3x3.pdf'
# -------------------------------------------------------------------------


def load_result(prefix, version):
    event = f'{prefix}_v{version}'
    return bilby.core.result.read_in_result(f'{event}/BNS_result.json')


def shades(cmap_name, n):
    """n well-separated colors from a sequential colormap."""
    cmap = plt.get_cmap(cmap_name)
    if n == 1:
        return [cmap(0.7)]
    return [cmap(x) for x in np.linspace(0.4, 0.9, n)]


def times_at_detectors(result, ifo_names):
    """Return [(detector_name, time_array), ...] for the given posterior."""
    ifos = bilby.gw.detector.InterferometerList(ifo_names)
    ra   = result.posterior['ra'].to_numpy()
    dec  = result.posterior['dec'].to_numpy()
    gt   = result.posterior['geocent_time'].to_numpy()
    out  = []
    for ifo in ifos:
        t = np.empty(gt.shape[0])
        for ip in range(gt.shape[0]):
            # https://github.com/dingo-gw/dingo/blob/main/dingo/gw/transforms/detector_transforms.py
            dt = ifo.time_delay_from_geocenter(ra[ip], dec[ip], gt[ip])
            t[ip] = gt[ip] + dt
        out.append((ifo.name, t))
    return out


def make_bins(arrays_ms, pad_frac=0.02):
    """Tight bin edges (in ms) covering a set of already ref-subtracted arrays."""
    lo  = min(a.min() for a in arrays_ms)
    hi  = max(a.max() for a in arrays_ms)
    pad = pad_frac * (hi - lo) if hi > lo else 1e-3
    return np.linspace(lo - pad, hi + pad, n_bins + 1)


n_cols = len(versions)
fig, axes = plt.subplots(3, n_cols, figsize=(5 * n_cols, 8.5))   # x free per panel
axes = np.atleast_2d(axes)

for j, version in enumerate(versions):
    # load both configurations for this column
    results = {name: load_result(cfg['prefix'], version) for name, cfg in configs.items()}

    # per-detector times (computed once, reused for binning and plotting)
    det_times = {name: times_at_detectors(results[name], cfg['ifo_names'])
                 for name, cfg in configs.items()}

    # per-column reference time; everything below is plotted in ms relative to it
    geocent = {name: results[name].posterior['geocent_time'].to_numpy() for name in configs}
    t_ref   = np.median(np.concatenate(list(geocent.values()))) if subtract_ref else 0.0
    to_ms   = lambda a: (a - t_ref) * 1e3

    # --- row 1: geocentric-time posterior (both configs overlaid) ---
    ax = axes[0, j]
    geo_ms = {name: to_ms(geocent[name]) for name in configs}
    bins = make_bins(list(geo_ms.values()))
    for name, cfg in configs.items():
        ax.hist(geo_ms[name], bins=bins, histtype='step', density=True,
                lw=2, color=cfg['geo_color'], label=cfg['geo_label'])
    ax.set_title(column_titles[j])
    ax.set_xlim(bins[0], bins[-1])
    if j == 0:
        ax.set_ylabel(r'$p(t_\mathrm{geocent})$')
        ax.legend(fontsize=font_value/1.2)

    # --- rows 2 & 3: time at each detector, one config per row ---
    for r, name in enumerate(det_row_order, start=1):
        cfg = configs[name]
        ax  = axes[r, j]
        times_ms = [to_ms(t) for _, t in det_times[name]]
        bins = make_bins(times_ms)
        for t_ms, lab, c in zip(times_ms, cfg['det_labels'], shades(cfg['cmap'], len(times_ms))):
            ax.hist(t_ms, bins=bins, histtype='step', density=True,
                    lw=2, color=c, label=lab)
        ax.set_xlim(bins[0], bins[-1])
        if j == 0:
            ax.set_ylabel(r'$p(t_d)$')
            ax.legend(fontsize=font_value/1.2)
        if r == 2:  # bottom row
            ax.set_xlabel(r'$t - t_\mathrm{ref}$ [ms]')

# no y tick values (density scale not needed), and tightened spacing
for ax in axes.ravel():
    ax.set_yticks([])

fig.subplots_adjust(wspace=0.08, hspace=0.18,
                    left=0.07, right=0.985, top=0.94, bottom=0.08)
fig.savefig(outfile, bbox_inches='tight')
plt.show()
