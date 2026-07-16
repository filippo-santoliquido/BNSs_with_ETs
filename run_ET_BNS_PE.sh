#!/bin/bash
#SBATCH --job-name=ET_BNS_test
#SBATCH --partition=serial
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=36
#SBATCH --mem-per-cpu=3G
#SBATCH --time=4-00:00:00
#SBATCH --output=/dev/null

source ~/miniforge3/etc/profile.d/conda.sh
conda activate bilby_xg

OUTDIR=ET_Delta_v62
mkdir -p ${OUTDIR}

python ET_BNS_PE.py \
    --detectors Delta \
    --luminosity-distance 600 \
    --theta-jn 0.3491 \
    --ra 3.4462 \
    --dec -0.4081 \
    --outdir ${OUTDIR} \
    --npool ${SLURM_CPUS_PER_TASK} > ${OUTDIR}/${SLURM_JOB_ID}.log 2>&1