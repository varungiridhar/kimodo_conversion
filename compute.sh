#!/bin/bash
#SBATCH -JSlurmPythonExample                    # Job name
#SBATCH --account=gts-agarg35                   # charge account
#SBATCH -N1 --gres=gpu:RTX_6000:1               # Number of nodes and GPUs (change to desired count)
#SBATCH --mem-per-gpu=48G                      # Memory per core
#SBATCH -t8:00:00                               # Duration of the job (2 hours)
#SBATCH -q embers                               # QOS Name
#SBATCH -oReport-%j.out                         # Combined output and error messages file
#SBATCH --output=slurm_out/Report-%A.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=vgiridhar6@gatech.edu        # E-mail address for notifications

module load anaconda3/2022.05.0.1               # Load module dependencies

srun "$@"
