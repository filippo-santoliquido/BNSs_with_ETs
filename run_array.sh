#!/bin/bash
#SBATCH --job-name=ET_BNS
#SBATCH --partition=serial
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem-per-cpu=3G
#SBATCH --time=4-00:00:00
#SBATCH --output=/dev/null

source ~/miniforge3/etc/profile.d/conda.sh
conda activate bilby_xg

LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" params.txt)
read OUTDIR DETECTORS DL THETA_JN RA DEC <<< "${LINE}"

mkdir -p ${OUTDIR}

python ET_BNS_PE.py \
    --detectors ${DETECTORS} \
    --luminosity-distance ${DL} \
    --theta-jn ${THETA_JN} \
    --ra ${RA} \
    --dec ${DEC} \
    --outdir ${OUTDIR} \
    --npool ${SLURM_CPUS_PER_TASK} > ${OUTDIR}/${SLURM_JOB_ID}.log 2>&1