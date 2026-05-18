#! /usr/bin/env bash
#
# Start persona servers in the slurm cluster.

set -euo pipefail

conda_root=$(dirname $(dirname $(which conda)))
. "$conda_root/etc/profile.d/conda.sh"

# conda activate persona-api
conda activate nyc-connections
this_dir=$(realpath $(dirname $0)/..)
export PYTHONPATH=$this_dir

GPU_TYPE=${GPU_TYPE:-a6000}

LLM_BASE_PORT=${LLM_BASE_PORT:-8808}

host=$(hostname)

function qa { squeue -o "%15i %9u %13P %40j %2t %10M %10m %3C %R"; }
function q { squeue -u $USER -o "%15i %9u %13P %40j %2t %10M %10m %3C %R"; }
function running_nodes { echo $(qa | (grep -P "persona-$1" || true) | awk '{print $NF}') | tr " " ","; }

already_running=$(q | (grep -P "persona-batch" || true))
if [[ -n "$already_running" ]]; then
  echo "servers already running for ${USER}"
  exit 1
fi

batch_nodes=$(running_nodes batch)

batch_excludes=$([[ -n "$batch_nodes" ]] && echo "-x $batch_nodes" || echo "")

# This one depends on the other two, so we need to find what hosts
# they were allocated to first.
echo "waiting for host assigment" && sleep 5
PERSONA_LLM_BASE_PORT=${PERSONA_LLM_BASE_PORT:-8808}
sbatch -J ${USER}-persona-batch $batch_excludes --gres gpu:${GPU_TYPE}:1 --time 20:00:00 --nodelist ink-ava\
  --wrap "uvicorn --factory llm.batch_inference_server:create_app --host 0.0.0.0 --port ${PERSONA_LLM_BASE_PORT}"

echo "waiting for host assigment" && sleep 5
base_llm_host=$(q | grep $USER-persona-batch | awk '{print $NF}').usc.edu
export PERSONA_LLM_BASE_URL=http://$base_llm_host:$PERSONA_LLM_BASE_PORT

echo
echo "Running persona servers for user $USER:"
q

echo
echo "Set these env vars on the client machine:"
echo "export PERSONA_LLM_BASE_URL=$PERSONA_LLM_BASE_URL"
