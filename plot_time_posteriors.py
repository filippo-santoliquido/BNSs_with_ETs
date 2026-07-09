"""
Two stacked arrival-time posterior panels for the ET Delta BNS runs.

Reproduces the bottom-left and bottom-right panels of the original 3x3 figure
(Delta detector-time posteriors), stacked vertically:
    top    -> version 6  (was bottom-left)
    bottom -> version 4  (was bottom-right)
"""

import numpy as np
import matplotlib.pyplot as plt
import bilby

font_value = 20
# Clean look, no grids, LaTeX-style STIX fonts (same as original)
plt.rcParams['axes.grid'] = False
plt.rcParams['grid.color'] = 'none'
plt.rcParams.update({
    "mathtext.fontset": "stix",
    "font.family": "STIXGeneral",
    "axes.labelsize": font_value,
    "axes.titlesize": font_value,
    "font.size": font_value,
    "legend.fontsize": font_value,
    "xtick.labelsize": font_value,
    "ytick.labelsize": font_value,
})

# ----------------------------- user settings -----------------------------
versions = [6, 4]          # top panel, bottom panel

delta = dict(prefix='ET_Delta', cmap='Oranges',
             ifo_names=['ET-EMR'],
             det_labels=['EMR-1', 'EMR-2', 'EMR-3'])

n_bins  = 50
outfile = 'time_posteriors.pdf'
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


fig, axes = plt.subplots(2, 1, figsize=(6, 8))
axes = np.atleast_1d(axes)

for row, version in enumerate(versions):
    result    = load_result(delta['prefix'], version)
    det_times = times_at_detectors(result, delta['ifo_names'])

    # per-panel reference time; x-axis in ms relative to it
    geocent = result.posterior['geocent_time'].to_numpy()
    t_ref   = np.median(geocent)
    to_ms   = lambda a, t_ref=t_ref: (a - t_ref) * 1e3

    ax       = axes[row]
    times_ms = [to_ms(t) for _, t in det_times]
    bins     = make_bins(times_ms)
    for t_ms, lab, c in zip(times_ms, delta['det_labels'],
                            shades(delta['cmap'], len(times_ms))):
        ax.hist(t_ms, bins=bins, histtype='step', density=True,
                lw=2, color=c, label=lab)
    ax.set_xlim(bins[0], bins[-1])
    ax.set_ylabel(r'$p(t_d)$')
    ax.set_xlabel(r'$t - t^\mathrm{inj}_\mathrm{geocent}$ [ms]')
    if version == 6:
        ax.legend(fontsize=font_value / 1.2)
        label = 'Figure 1 (top)'
    else:
        label = 'Figure 4'

    ax.text(0.03, 0.95, label, transform=ax.transAxes,
            ha='left', va='top', fontsize=font_value / 1.2,
            bbox=dict(boxstyle='round', facecolor='white',
                      edgecolor='0.7', alpha=0.8))
    ax.set_yticks([])

fig.subplots_adjust(hspace=0.40)#, left=0.12, right=0.98, top=0.97, bottom=0.08)
fig.savefig(outfile, bbox_inches='tight')
plt.show()
