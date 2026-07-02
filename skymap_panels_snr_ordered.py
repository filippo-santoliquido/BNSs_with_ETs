import os
import re
import glob
import json
import subprocess

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LinearSegmentedColormap, to_hex
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

import astropy.units as u
from astropy.table import Table
from astropy.time import Time
from astropy.coordinates import SkyCoord

import ligo.skymap.plot                      # registers the geo/astro projections
from ligo.skymap import plot, moc, postprocess
from ligo.skymap.io import fits

# ----------------------------------------------------------------------
# Fonts: STIX mathtext (no external LaTeX needed)
# ----------------------------------------------------------------------
font_value = 20
plt.rcParams['axes.grid']  = False
plt.rcParams['grid.color'] = 'none'
plt.rcParams.update({
    "mathtext.fontset": "stix",
    "font.family":      "STIXGeneral",
    "axes.labelsize":   font_value,
    "axes.titlesize":   font_value,
    "font.size":        font_value,
    "legend.fontsize":  font_value,
    "xtick.labelsize":  font_value,
    "ytick.labelsize":  font_value,
})

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
versions   = np.arange(36, 46)   # v36..v45 -> exactly 10 events
print(f'versions = {versions}')
order_by   = '2L'         # sort panels by this SNR: '2L', 'Delta', or 'mean'
projection = 'geo degrees mollweide'   # geographic frame -> continents + obstime
ncols, nrows = 2, 5
nslots = ncols * nrows

LIGO_SKYMAP_STATS = "/home/santoliquido/anaconda3/envs/bilby_xg/bin/ligo-skymap-stats"

# Sequential colormaps: hue = configuration, shade = SNR.
shade_lo, shade_hi = 0.35, 1.0

def _truncate(cmap, lo, hi, n=256):
    return LinearSegmentedColormap.from_list(
        f'{cmap.name}_t', cmap(np.linspace(lo, hi, n))
    )

cmap_2L    = _truncate(plt.cm.Blues,   shade_lo, shade_hi)
cmap_delta = _truncate(plt.cm.Oranges, shade_lo, shade_hi)
CMAP   = {'2L': cmap_2L, 'Delta': cmap_delta}
PREFIX = {'2L': '2L', 'Delta': r'$\Delta$'}   # 2L upright, Delta in math

# ----------------------------------------------------------------------
# Data access helpers (tolerant: return None when not ready)
# ----------------------------------------------------------------------
DIRS = {'2L': 'ET_2L_MisA', 'Delta': 'ET_Delta'}

def read_snr(version, config):
    """Network optimal SNR parsed from the Bilby log, or None if unavailable."""
    path = f'{DIRS[config]}_v{version}/BNS.log'
    if not os.path.exists(path):
        return None
    with open(path) as f:
        text = f.read()
    m = re.search(r'Network optimal SNR is ([0-9]+(?:\.[0-9]+)?)', text)
    return float(m.group(1)) if m else None

def load_cls_table(version, config):
    """Credible-level table for contour_hpx, or None if the FITS is missing."""
    path = f'{DIRS[config]}_v{version}/BNS_skymap.fits'
    if not os.path.exists(path):
        return None
    skymap = fits.read_sky_map(path, moc=True)
    dA  = moc.uniq2pixarea(skymap['UNIQ'])
    dP  = skymap['PROBDENSITY'] * dA
    cls = 100 * postprocess.find_greedy_credible_levels(dP, skymap['PROBDENSITY'])
    return Table({'UNIQ': skymap['UNIQ'], 'CLS': cls})

def ensure_stats(version, config):
    """Run ligo-skymap-stats once to produce out.dat if it is not there yet."""
    out   = f'{DIRS[config]}_v{version}/out.dat'
    fitsf = f'{DIRS[config]}_v{version}/BNS_skymap.fits'
    if os.path.exists(out) and os.path.getsize(out) > 0:
        return True
    if not os.path.exists(fitsf):
        return False
    print(f'Running ligo-skymap-stats for the {config} configuration of v{version}...')
    try:
        subprocess.run(
            [LIGO_SKYMAP_STATS, fitsf, "-p", "50", "90",
             "-o", out, "--cosmology", "--modes"],
            check=True,
        )
        return os.path.exists(out)
    except Exception as e:
        print(f'ligo-skymap-stats failed for {DIRS[config]}_v{version}: {e}')
        return False

def read_area90(version, config):
    """90% credible area [deg^2] from out.dat, or None if unavailable."""
    if not ensure_stats(version, config):
        return None
    try:
        df = pd.read_csv(f'{DIRS[config]}_v{version}/out.dat', sep='\t', skiprows=1)
        return float(df['area(90)'].loc[0])
    except Exception as e:
        print(f'could not read area(90) for {DIRS[config]}_v{version}: {e}')
        return None

def load_injection(version):
    """Injection parameters (ra, dec, geocent_time) from the Bilby result.

    Same injected signal for both networks, so either directory works.
    Adjust the glob / path here if your result files live elsewhere.
    """
    for cfg in ('2L', 'Delta'):
        d = f'{DIRS[cfg]}_v{version}'
        candidates = (sorted(glob.glob(f'{d}/*result*.json'))
                      + sorted(glob.glob(f'{d}/*result*.hdf5'))
                      + sorted(glob.glob(f'{d}/*result*.h5')))
        for fpath in candidates:
            try:
                if fpath.endswith('.json'):
                    with open(fpath) as fh:
                        inj = json.load(fh).get('injection_parameters')
                    if inj:
                        return inj
                else:
                    import bilby
                    return bilby.result.read_in_result(fpath).injection_parameters
            except Exception as e:
                print(f'could not read injection from {fpath}: {e}')
    return None

# ----------------------------------------------------------------------
# Probe availability per (version, config)
# A config is plottable only if BOTH its SNR and its FITS exist.
# ----------------------------------------------------------------------
snr, avail = {}, {}
for v in versions:
    snr[v], avail[v] = {}, {}
    for c in ('2L', 'Delta'):
        s = read_snr(v, c)
        fits_ok = os.path.exists(f'{DIRS[c]}_v{v}/BNS_skymap.fits')
        snr[v][c]   = s
        avail[v][c] = (s is not None) and fits_ok

ready   = [v for v in versions if avail[v]['2L'] or avail[v]['Delta']]
skipped = [v for v in versions if v not in ready]
if skipped:
    which = ', '.join(f'v{v}' for v in skipped)
    print(f'Not ready yet, so leaving them out: {which}')
partial = [v for v in ready if not (avail[v]['2L'] and avail[v]['Delta'])]
if partial:
    which = ', '.join(f'v{v}' for v in partial)
    print(f'Only one configuration finished for {which}; plotting just that one.')

# ----------------------------------------------------------------------
# Order panels low -> high SNR (fall back to whatever config is available)
# ----------------------------------------------------------------------
def sort_key(v):
    if order_by in ('2L', 'Delta') and avail[v][order_by]:
        return snr[v][order_by]
    have = [snr[v][c] for c in ('2L', 'Delta') if avail[v][c]]
    return sum(have) / len(have)

versions_sorted = sorted(ready, key=sort_key)
if len(versions_sorted) > nslots:
    print(f'{len(versions_sorted)} events are ready but the grid only holds '
          f'{nslots} panels, so I am showing the {nslots} with the lowest SNR.')
    versions_sorted = versions_sorted[:nslots]

all_snr = [snr[v][c] for v in versions for c in ('2L', 'Delta') if avail[v][c]]
norm = Normalize(vmin=min(all_snr), vmax=max(all_snr))

def plot_land(ax, edgecolor='0.6', lw=0.4):
    """Draw grey coastline outlines only (no fill), kept subtle.

    plot.coastlines() returns a flat list [lon0, lat0, lon1, lat1, ...], which
    ax.plot unpacks as successive line segments.
    """
    ax.plot(*plot.coastlines(), transform=ax.get_transform('world'),
            color=edgecolor, lw=lw, zorder=0.5)

# ----------------------------------------------------------------------
# Figure (always 2 x 5; empty slots left blank; compact spacing)
# ----------------------------------------------------------------------
fig = plt.figure(figsize=(8, 11.5))
fig.subplots_adjust(left=0.05, right=0.95, top=0.90, bottom=0.04,
                    wspace=0.05, hspace=0.22)

panel_summary = []
panel_ra  = []   
panel_dec = []   

for slot in range(nslots):
    if slot >= len(versions_sorted):
        continue                      # leave this slot empty, layout unchanged
    v = versions_sorted[slot]

    # obstime: prefer the injection time; fall back to the FITS GPS time
    inj = load_injection(v)
    if inj is not None and 'geocent_time' in inj:
        obstime = Time(inj['geocent_time'], format='gps')
    else:
        obstime = None
        for c in ('2L', 'Delta'):
            if avail[v][c]:
                meta = fits.read_sky_map(
                    f'{DIRS[c]}_v{v}/BNS_skymap.fits', moc=True).meta
                if meta.get('gps_time') is not None:
                    obstime = Time(meta['gps_time'], format='gps')
                break
        if obstime is None:
            print(f'v{v}: no obstime found, continents may be misaligned')

    ax = fig.add_subplot(nrows, ncols, slot + 1,
                         projection=projection, obstime=obstime)

    # panel letter, bottom-left
    label = chr(97 + slot)   # 'a', 'b', 'c', ...
    ax.text(0.05, 0.05, f'({label})', transform=ax.transAxes,
            fontsize=font_value / 2.6, 
            ha='left', va='bottom', zorder=10,
            bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                      edgecolor='none', alpha=0.75))
    
    # SNR ratio for this event (2L / Delta)
    if avail[v]['2L'] and avail[v]['Delta']:
        ratio = snr[v]['2L'] / snr[v]['Delta']
        panel_summary.append(f'({label}) {ratio:.2f}')
    else:
        panel_summary.append(f'({label}) n/a')

    # RA/dec for this panel
    if inj is not None and {'ra', 'dec'} <= set(inj):
        panel_ra.append(inj['ra'])
        panel_dec.append(inj['dec'])
    else:
        panel_ra.append(float('nan'))
        panel_dec.append(float('nan'))

    legend_handles, legend_labels = [], []
    for c in ('2L', 'Delta'):
        if not avail[v][c]:
            continue
        table = load_cls_table(v, c)
        color = to_hex(CMAP[c](norm(snr[v][c])))
        ax.contour_hpx((table, 'ICRS'), colors=color,
                       linewidths=1, levels=[50, 90], order='nearest-neighbor')

        area = read_area90(v, c)
        if area is not None:
            label = (rf'{PREFIX[c]} ($\Delta \Omega_{{90\%}} = {area:.1f}$ '
                     rf'deg$^2$, $\rho = {snr[v][c]:.1f}$)')
        else:
            label = rf'{PREFIX[c]} ($\rho = {snr[v][c]:.1f}$)'
        legend_handles.append(Line2D([0], [0], color=color, lw=2))
        legend_labels.append(label)

    # grey, shaded continents
    plot_land(ax)

    # true location
    if inj is not None and {'ra', 'dec'} <= set(inj):
        c_true = SkyCoord(ra=inj['ra'], dec=inj['dec'], unit='rad', frame='icrs')
        ax.scatter_coord(c_true, marker='*', s=80, color='limegreen',
                         edgecolor='black', linewidths=0.4, zorder=5)

    ax.grid(True, color='grey', alpha=0.25, ls='--')
    for coord in ax.coords:
        coord.set_ticklabel(fontsize=font_value / 4)
        coord.set_axislabel('')

    # single-row legend above the panel, lines colored to match its contours
    ax.legend(legend_handles, legend_labels,
              ncol=len(legend_handles), loc='lower center',
              bbox_to_anchor=(0.5, 1.0), frameon=False,
              fontsize=font_value / 2.6, handlelength=1.2,
              columnspacing=1.0, handletextpad=0.4)

print('SNR ratio ρ_2L/ρ_Δ per panel:', '  '.join(panel_summary))
print('RA  (rad), panel order:', '  '.join(f'{x:.4f}' for x in panel_ra))
print('Dec (rad), panel order:', '  '.join(f'{x:.4f}' for x in panel_dec))

# ----------------------------------------------------------------------
# Two SNR colorbars on top (shade = SNR)
# ----------------------------------------------------------------------
cax_2L    = fig.add_axes([0.12, 0.93, 0.34, 0.010])
cax_delta = fig.add_axes([0.54, 0.93, 0.34, 0.010])

cb1 = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_2L),
                   cax=cax_2L, orientation='horizontal')
cb2 = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_delta),
                   cax=cax_delta, orientation='horizontal')
cb1.set_label(r'2L - optimal SNR ($\rho$)', fontsize=font_value / 1.8)
cb2.set_label(r'$\Delta$ - optimal SNR ($\rho$)', fontsize=font_value / 1.8)
for cb in (cb1, cb2):
    cb.ax.xaxis.set_ticks_position('top')
    cb.ax.xaxis.set_label_position('top')
    cb.ax.tick_params(labelsize=font_value / 2.2)

plt.savefig('skymap_panels_snr_ordered.pdf', format='pdf',
            bbox_inches='tight', pad_inches=0.02)
plt.show()
plt.close()
