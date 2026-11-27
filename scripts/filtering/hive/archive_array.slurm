#!/bin/bash
#SBATCH --job-name=fc_archive
#SBATCH --account=genome-center-grp
#SBATCH --partition=high
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --array=0-17%6
#SBATCH --output=${VGIC_CLUSTER_ROOT}/scripts/filter_chain/logs/archive-%A_%a.out
#SBATCH --error=${VGIC_CLUSTER_ROOT}/scripts/filter_chain/logs/archive-%A_%a.err
# One array task per condition: pack its saved-recycle PDBs into the single .tar.gz that step 1 of
# Brandon's pipeline reads. Each task writes its own archive, which is what Quobyte wants, and
# writes through a .part so an interrupted task never leaves something that looks finished. Six at
# a time because this is read-heavy on the shared filesystem, not because of a CPU limit.
set -euo pipefail

S=${VGIC_CLUSTER_ROOT}/scripts/filter_chain
MAMBA=${VGIC_CLUSTER_HOME}/apps/micromamba/bin/micromamba
COLABFOLD_ENV=${VGIC_CLUSTER_HOME}/apps/localcolabfold/colabfold-conda
export XDG_CACHE_HOME=${VGIC_CLUSTER_HOME}/.cache
export TMPDIR=${VGIC_CLUSTER_HOME}/.tmp
export MAMBA_ROOT_PREFIX=${VGIC_CLUSTER_HOME}/.mamba_envs
mkdir -p "$TMPDIR" "$S/logs"

set +u
if ! command -v module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load gcc/13.2.0
eval "$($MAMBA shell hook --shell bash)"
micromamba activate "$COLABFOLD_ENV"
set -u

echo "condition index ${SLURM_ARRAY_TASK_ID} on $(hostname), started $(date)"
python "$S/archive_cohorts.py" pack --index "${SLURM_ARRAY_TASK_ID}"
echo "finished $(date)"
