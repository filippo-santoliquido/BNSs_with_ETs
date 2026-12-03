#!/bin/bash
#SBATCH --job-name=ET_nlive
#SBATCH --partition=serial
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=4-00:00:00
#SBATCH --output=/dev/null

PARAMS=params_test.txt
NLIVE=(1500 1750 2000)
N=$(grep -c . "${PARAMS}")
ROW=$(( (SLURM_ARRAY_TASK_ID - 1) % N + 1 ))
IDX=$(( (SLURM_ARRAY_TASK_ID - 1) / N ))
NLIVE_VALUE=${NLIVE[$IDX]}

source ~/miniforge3/etc/profile.d/conda.sh
conda activate bilby_xg

LINE=$(sed -n "${ROW}p" "${PARAMS}")

read SRCDIR DETECTORS DL THETA_JN RA DEC FSR EARTH HOM ASD<<< "${LINE}"

OUTDIR="${SRCDIR}_nl${NLIVE_VALUE}"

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
    --nlive ${NLIVE_VALUE} \
    --npool ${SLURM_CPUS_PER_TASK} > ${OUTDIR}/${SLURM_JOB_ID}.log 2>&1