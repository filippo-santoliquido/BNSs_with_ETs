# Localizing binary neutron stars with the Einstein Telescope: a full Bayesian comparison of the triangular and 2L configurations

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25232454.svg?v=1)](https://doi.org/10.5281/zenodo.25232454)

Code to run the binary neutron star (BNS) injections and to reproduce the figures of
[arXiv:2610.27081](https://arxiv.org/abs/2610.27081), which compares the sky localization of a
GW170817-like BNS with two Einstein Telescope configurations:

- **Δ**: one 10 km triangle at the Meuse–Rhine (EMR) site (`ET-EMR`);
- **2L**: two 15 km L-shaped detectors with misaligned arms, in Sardinia (`ET_1L_IT`) and Lusatia (`ET_1L_DE`).

Parameter estimation uses full Bayesian inference with a fork of
[Bilby](https://git.ligo.org/filippo.santoliquido/bilby/-/tree/freq_dep_antenna_response_HM)
that models the frequency-dependent detector response (Earth rotation and finite-size effects)
with higher-order modes, and includes Bilby
[PR #1016](https://github.com/bilby-dev/bilby/pull/1016), which corrects the triangular detector geometry.
Sampling is done with [nessai](https://github.com/mj-will/nessai).

The results of all the runs used in the paper (posterior samples, sky maps, logs and diagnostic plots) are available on Zenodo at [10.5281/zenodo.25232454](https://doi.org/10.5281/zenodo.25232454). With them you can reproduce all the figures without running the parameter estimation, as described in [Reproducing the figures](#reproducing-the-figures).

## Requirements

- An HPC cluster with SLURM. 
- [Miniforge](https://github.com/conda-forge/miniforge) (or any conda installation).
- Python 3.11.

## Installation

```bash
# 1. this repository
git clone https://github.com/filippo-santoliquido/BNSs_with_ETs.git
cd BNSs_with_ETs

# 2. the Bilby fork, cloned INSIDE this repository as bilby-x-g/ (it is ignored by git)
git clone -b freq_dep_antenna_response_HM https://git.ligo.org/filippo.santoliquido/bilby.git bilby-x-g

# 3. the conda environment used by the SLURM scripts
conda create -n bilby_xg -c conda-forge python=3.11
conda activate bilby_xg
pip install -e ./bilby-x-g
pip install "lalsuite>=7.26.13" "nessai>=0.15.2" "nessai-bilby>=0.3.1" "dynesty<3" "astropy>=7.2" \
            ligo.skymap corner jupyter
```

Check that Python picks up the fork and not another Bilby installation:

```bash
python -c "import bilby; print(bilby.__file__)"   # should point inside bilby-x-g/
```

Every run also prints `Using bilby from ...` at the top of `<run folder>/<job id>.log`.

Keep the fork in `bilby-x-g/` inside this repository: `MakeSkymaps.ipynb` reads the noise curves from
`bilby-x-g/bilby/gw/detector/noise_curves/` for the PSD comparison figure. The runs with the
low-frequency ASD also use the fork's noise curves (`psd_et_{10,15}km_tf_baseline.txt`).

## Running the injections with SLURM

### 1. Adapt the SLURM scripts to your cluster

All run scripts (`run_array.sh`, `run_array_nlive.sh`) contain three site-specific lines:

```bash
#SBATCH --partition=serial                      # your partition
source ~/miniforge3/etc/profile.d/conda.sh      # path to your conda installation
conda activate bilby_xg
```

and the resources `--cpus-per-task=32`, `--mem=120G`, `--time=4-00:00:00`. Change them if needed.
SLURM's own output goes to `/dev/null`; each run writes its log to `<run folder>/<job id>.log` and `<run folder>/BNS.log`.

### 2. The injection list: `params.txt`

Each line of `params.txt` is one run:

```
OUTDIR  DETECTORS  DL[Mpc]  THETA_JN[rad]  RA[rad]  DEC[rad]  FSR  EARTH  HOM  ASD
```

| Column | Meaning |
|---|---|
| `DETECTORS` | `Delta` or `2L_MisA` |
| `FSR` | `1` full finite-size response, `0` long-wavelength approximation (LWA) |
| `EARTH` | `1` Earth rotation included, `0` static detector |
| `HOM` | `1` modes (2,2), (2,1), (3,2), (3,3), (4,4); `0` only (2,2) |
| `ASD` | `HF` high-frequency ASD (f_min = 6 Hz) or `HFLF` high- and low-frequency ASD (f_min = 3 Hz) |

Every run is done for both configurations (one line for Δ, one for 2L), with the GW170817-like source
(IMRPhenomXPHM, zero-noise injection):

| Runs | Lines | Description |
|---|---|---|
| v70–v78 | 1–18 | distance scan 40–2000 Mpc, θ_jn = 20°, GW170817 sky position |
| v79–v88 | 19–38 | ten sky positions at 600 Mpc, θ_jn = 20° |
| v89–v98 | 39–58 | the same sky positions, θ_jn = 60° |
| v99–v101 | 59–64 | 40 Mpc with LWA / no Earth rotation / (2,2) only |
| v102 | 65–66 | 2000 Mpc with the HFLF ASD (f_min = 3 Hz) |
| v103–v105 | 67–72 | 600 Mpc with LWA / no Earth rotation / (2,2) only |
| v106–v108 | 73–78 | 2000 Mpc with LWA / no Earth rotation / (2,2) only |

### 3. Submit

All 78 runs as one job array (line *i* of `params.txt` = array task *i*):

```bash
sbatch --array=1-78 run_array.sh
```

To run only some of them, or to limit how many run at the same time:

```bash
sbatch --array=9,10 run_array.sh        # v74 only (Δ and 2L)
sbatch --array=1-78%10 run_array.sh     # at most 10 jobs at once
```

**Live-points runs.** Some figures use runs with a different number of live points (the default is 2500).
They are listed in `params_test.txt` (5 runs) and launched for 1500, 1750 and 2000 live points:

```bash
sbatch --array=1-15 run_array_nlive.sh   # 5 runs x 3 values -> <run>_nl1500, _nl1750, _nl2000
```

These reuse the injected data of the corresponding run in `params.txt` if it already exists, so it is
best to run them after the main array.

**Resuming.** Re-submitting the same array is safe: finished runs (those with
`BNS_reweight_result_subset.json`) exit immediately, and interrupted runs resume from the nessai
checkpoint and from the likelihood evaluations already cached in `reweight_cache/`.

**A single run without SLURM**, e.g. on an interactive node:

```bash
python ET_BNS_PE.py --detectors Delta --luminosity-distance 40 --theta-jn 0.3491 \
    --ra 3.4462 --dec -0.4081 --fsr 1 --earth 1 --hom 1 --asd HF \
    --outdir ET_Delta_v70 --npool 32
```

`python ET_BNS_PE.py --help` lists all options.

### 4. What each run produces

Each run folder (e.g. `ET_Delta_v74/`) contains, among others:

- `BNS.log`: injected redshift and optimal SNR, sampling time;
- `*_frequency_domain_data.dat`: the injected frequency-domain data;
- `BNS_result.json`: posterior samples;
- `BNS_skymap.fits`: the sky map;
- `BNS_corner.png`: corner plot;
- `BNS_reweight_result_subset.json`: 500 posterior samples re-evaluated with the exact likelihood, used to check the relative-binning accuracy;
- `launch_script.py`: a copy of the script that produced the run.

### 5. Sky-map statistics

Credible areas and volumes are computed with `ligo-skymap-stats` and stored in `out.dat` in each run folder.
`MakeSkymaps.ipynb` and `Skymap_nlive_v72.ipynb` create it automatically if it is missing; to create it for all runs at once:

```bash
for d in ET_Delta_v* ET_2L_MisA_v*; do
  if [ -f "$d/BNS_skymap.fits" ] && [ ! -f "$d/out.dat" ]; then
    ligo-skymap-stats "$d/BNS_skymap.fits" -p 50 90 -o "$d/out.dat" --cosmology --modes
  fi
done
```

## Reproducing the figures

You can either run the injections yourself, as described above, or download the results from Zenodo into the top folder of this repository:

```bash
wget -O results.zip "https://zenodo.org/records/25232454/files/results.zip?download=1"
unzip results.zip
```

This creates the run folders `ET_Delta_v*` and `ET_2L_MisA_v*` where the notebooks and scripts expect them, already including `out.dat`, so step 5 above is not needed. The archive contains only the runs used in the paper, v47 and v70–v102, with the Δ runs v72, v99 and v100 available only with 2000, 1750 and 1750 live points (`_nl2000`, `_nl1750`). The injected frequency-domain data are not included, and `skymap_nlive_v72.pdf` and the summary of v103–v108 in `collect_results.ipynb` still require running those injections.

Run the notebooks and scripts from the top folder of this repository, after the runs they need are finished.

| Figure | Made by | Runs needed |
|---|---|---|
| `injections_left.pdf`, `injections_right.pdf` | `MakeTable.ipynb` | v70–v78 (+ Δ `v72_nl2000`) |
| `skymap_contours_v{74,78,102}.png` | `MakeSkymaps.ipynb` | v74, v78, v102 |
| `Delta_ra_dec_dL_i_high_snr_check_approx_deg.pdf`, `2L_ra_dec_dL_i_high_snr_check_approx_deg.pdf` | `MakeSkymaps.ipynb` | v70, v99, v100, v101 (+ Δ `v99_nl1750`, `v100_nl1750`) |
| `psd_comp.pdf` | `MakeSkymaps.ipynb` | none (noise curves in `bilby-x-g/`) |
| `2L_v6_TEOBResumS.pdf`, `Delta_v6_TEOBResumS.pdf` | `MakeSkymaps.ipynb` | v74 and the TEOBResumS run v47 (see below) |
| `comparison_topdown_v{74,78,102}.png` | `MakeVolumeMap.ipynb` | v74, v78, v102 |
| `skymap_nlive_v72.pdf` | `Skymap_nlive_v72.ipynb` | Δ `v72_nl{1500,1750,2000}` |
| `skymap_panels_snr_ordered_v79-88.pdf`, `skymap_panels_snr_ordered_v89-98.pdf` | `python skymap_panels_snr_ordered.py` | v79–v98 |
| `time_posteriors.pdf` | `python plot_time_posteriors.py` | Δ v70, v74 |
| `snr_ratio_test/check_snr_ratio.pdf` | `python snr_ratio_test.py`, then `snr_ratio_plot.ipynb` | none (population SNRs computed on the fly) |
| `TEOB_Experiment/ET_1L_IT.png` | `python teobresums_plots.py` | none (needs TEOBResumS, see below) |

`MakeTable.ipynb`, `skymap_panels_snr_ordered.py` and `collect_results.ipynb` read `out.dat`, so run step 5 first.
`collect_results.ipynb` gathers the summary numbers of all runs (v70–v108).
`HF_psd_and_injection_parameters/MakePSD_and_InjectionParameters.ipynb` builds the high-frequency ASD files
`ET_{10,15}_HF_psd_pub.txt` from the ET sensitivity curves.

## Optional: the TEOBResumS comparison

The comparison between IMRPhenomXPHM and TEOBResumS uses the `GIOTTO` branch of
[TEOBResumS](https://bitbucket.org/teobresums/teobresums), compiled inside this repository as `GIOTTO/`
(ignored by git), with the `bilby_xg` environment active:

```bash
git clone -b GIOTTO https://bitbucket.org/teobresums/teobresums.git GIOTTO
conda activate bilby_xg
cd GIOTTO/Python
make
cd ../..
```

`ET_BNS_PE_TEOBResumS.py` and `teobresums_plots.py` are experimental scripts with hard-coded settings:

- the line `sys.path.insert(0, ".../GIOTTO/Python")` at the top of both files must point to your `GIOTTO/Python` folder;
- `ET_BNS_PE_TEOBResumS.py` has no command-line options: set `detectors` (`'Delta'` or `'2L_MisA'`), `outdir` and the injection parameters at the top of the script.

The paper compares the TEOBResumS runs `ET_Delta_v47` and `ET_2L_MisA_v47` with the IMRPhenomXPHM runs v74.
There is no dedicated SLURM script; use the same resources as `run_array.sh`. 


## Citation

If you use this code or the data, please cite the paper ([arXiv:2610.27081](https://arxiv.org/abs/2610.27081)) and the dataset:

```bibtex
@dataset{santoliquido_2026_25232454,
  author    = {Santoliquido, Filippo and Tissino, Jacopo and Branchesi, Marica and Dupletsa, Ulyana},
  title     = {Localizing binary neutron stars with the Einstein Telescope: a full Bayesian comparison of the triangular and 2L configurations},
  month     = dec,
  year      = 2026,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25232454},
  url       = {https://doi.org/10.5281/zenodo.25232454},
}
```
