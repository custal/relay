#!/bin/bash

#SBATCH --time=24:00:00
#SBATCH --job-name=sinter_relaybp
#SBATCH --nodes=4
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=40
#SBATCH --hint=nomultithread
#SBATCH --mem=0

#? --- MODULES & VENV --------------------------------------------------------
cd /home/ucaprco/Scratch/code/relay
module purge
module load ucl-stack/2026-03
module load default-modules/2026-03
module load python/3.11.6/gcc-12.3.0

source /home/ucaprco/Scratch/code/relay/relay_venv/bin/activate

#? --- ENVIRONMENT ------------------------------------------------------------
export OMP_NUM_THREADS=1

# Get node list as array
nodes=($(scontrol show hostnames $SLURM_JOB_NODELIST))

#? --- RUN --------------------------------------------------------------------
for i in {0..3}; do
    echo "Launching task_id=$i on node ${nodes[$i]}"
    srun --nodes=1 --ntasks=1 --nodelist="${nodes[$i]}" --exclusive \
         --cpu-bind=cores \
         python3 /home/ucaprco/Scratch/code/relay/examples/check_cpp_consistency.py -tid $i \
         > /home/ucaprco/Scratch/code/relay/examples/slurm/output-${SLURM_JOB_ID}_${i}.out 2>&1 &

done

wait

echo "[$(date)] Job finished"
