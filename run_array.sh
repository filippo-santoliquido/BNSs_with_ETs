#!/bin/bash
#SBATCH --job-name=ET_BNS
#SBATCH --partition=serial
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=4-00:00:00
#SBATCH --output=/dev/null

source ~/miniforge3/etc/profile.d/conda.sh
conda activate bilby_xg

LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" params.txt)
read OUTDIR DETECTORS DL THETA_JN RA DEC FSR EARTH HOM ASD<<< "${LINE}"

if [ -f "${OUTDIR}/BNS_reweight_result_subset.json" ]; then
    exit 0
fi

mkdir -p ${OUTDIR}

python ET_BNS_PE.py \
    --detectors ${DETECTORS} \
    --luminosity-distance ${DL} \
    --theta-jn ${THETA_JN} \
    --ra ${RA} \
    --dec ${DEC} \
    --fsr ${FSR} \
    --earth ${EARTH} \
    --hom ${HOM} \
    --asd ${ASD} \
    --outdir ${OUTDIR} \
    --npool ${SLURM_CPUS_PER_TASK} > ${OUTDIR}/${SLURM_JOB_ID}.log 2>&1