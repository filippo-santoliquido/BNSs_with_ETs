#!/bin/bash
#SBATCH --job-name=Delta_40Mpc_Earth
#SBATCH --partition=serial
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem-per-cpu=3G
#SBATCH --time=4-00:00:00
#SBATCH --output=/dev/null

CONFIG=Delta

OUTDIR=ET_${CONFIG}_v102
mkdir -p ${OUTDIR}

source ~/miniforge3/etc/profile.d/conda.sh
conda activate bilby_xg

python ET_BNS_PE.py \
    --detectors ${CONFIG} \
    --luminosity-distance 40 \
    --theta-jn 0.3491 \
    --ra 3.4462 \
    --dec -0.4081 \
    --outdir ${OUTDIR} \
    --npool ${SLURM_CPUS_PER_TASK} > ${OUTDIR}/${SLURM_JOB_ID}.log 2>&1