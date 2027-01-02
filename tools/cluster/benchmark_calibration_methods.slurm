#!/bin/bash
# usage: CODE=<code copy> sbatch --job-name=NAME benchmark_calibration_methods.slurm [options of the script]
# Leonardo DCGP, one node, one task per detector (8)
#SBATCH --account=INF26_litebird_0
#SBATCH --partition=dcgp_usr_prod
#SBATCH --qos=dcgp_qos_dbg
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=14
#SBATCH --mem=480G
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
cd "$SLURM_SUBMIT_DIR"
shopt -s expand_aliases
source ~/.bashrc
load_lbs
set -eu
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$CODE/src NUMBA_CACHE_DIR=$PWD/numba_cache_$SLURM_JOB_ID
echo "Job $SLURM_JOB_ID on $SLURM_JOB_NODELIST, pysanepic $(cat "$CODE/COMMIT"), options: $*"
srun --cpu-bind=cores python "$CODE/tools/benchmark_calibration_methods.py" --out "${SLURM_JOB_NAME}_$SLURM_JOB_ID.json" --verbose "$@"
echo "Finished at $(date)"
