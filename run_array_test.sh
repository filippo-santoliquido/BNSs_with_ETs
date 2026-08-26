#!/bin/bash
#SBATCH --job-name=ET_TEST
#SBATCH --partition=serial
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=4-00:00:00
#SBATCH --output=/dev/null

PARAMS=params_test.txt
VARIANTS=(gwprop augment)

N=$(grep -c . "${PARAMS}")
ROW=$(( (SLURM_ARRAY_TASK_ID - 1) % N + 1 ))
IDX=$(( (SLURM_ARRAY_TASK_ID - 1) / N ))
VARIANT=${VARIANTS[$IDX]}

source ~/miniforge3/etc/profile.d/conda.sh
conda activate bilby_xg

LINE=$(sed -n "${ROW}p" "${PARAMS}")
read SRCDIR DETECTORS DL THETA_JN RA DEC FSR EARTH HOM ASD<<< "${LINE}"

OUTDIR="${SRCDIR}_${VARIANT}"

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
    --data-dir ${SRCDIR} \
    --sampler-preset ${VARIANT} \
    --npool ${SLURM_CPUS_PER_TASK} > ${OUTDIR}/${SLURM_JOB_ID}.log 2>&1