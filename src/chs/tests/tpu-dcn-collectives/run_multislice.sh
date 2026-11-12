#!/usr/bin/env bash
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Runs a command as this host's worker of a multi-slice TPU job.
#
# MULTISLICE_NODE_ROLES lists node=slice:worker, MULTISLICE_SLICE_HOSTS lists
# slice=address,... in worker order, MULTISLICE_SLICE_POOLS lists slice=node
# pool, and MULTISLICE_COORDINATOR_ADDRESS is the address of worker 0 of
# slice 0.

set -euo pipefail

node_name="${MY_NODE_NAME:-$(hostname)}"
role=$(tr ',' '\n' <<<"${MULTISLICE_NODE_ROLES}" |
  awk -F= -v node="${node_name}" '$1 == node {print $2}')
if [[ -z "${role}" ]]; then
  echo "Node ${node_name} has no role in this multi-slice job." >&2
  exit 1
fi
slice_id="${role%%:*}"
worker_id="${role##*:}"
slice_hosts=$(tr ';' '\n' <<<"${MULTISLICE_SLICE_HOSTS}" |
  awk -F= -v slice="${slice_id}" '$1 == slice {print $2}')
if [[ -z "${slice_hosts}" ]]; then
  echo "Slice ${slice_id} has no hosts in this multi-slice job." >&2
  exit 1
fi
slice_pool=$(tr ';' '\n' <<<"${MULTISLICE_SLICE_POOLS}" |
  awk -F= -v slice="${slice_id}" '$1 == slice {print $2}')
if [[ -z "${slice_pool}" ]]; then
  echo "Slice ${slice_id} has no node pool in this multi-slice job." >&2
  exit 1
fi

process_port="${TPU_PROCESS_PORT:-8471}"
unset TPU_PROCESS_ADDRESSES TPU_PROCESS_PORT TORCH_TPU_SLICEBUILDER_ADDRESSES
IFS=, read -ra slice_host_list <<<"${slice_hosts}"
if ((${#slice_host_list[@]} > 1)); then
  process_addresses=("${slice_host_list[@]/%/:${process_port}}")
  TPU_PROCESS_ADDRESSES=$(IFS=,; echo "${process_addresses[*]}")
  export TPU_PROCESS_PORT="${process_port}" TPU_PROCESS_ADDRESSES
fi

export TPU_WORKER_ID="${worker_id}"
export TPU_WORKER_HOSTNAMES="${slice_hosts}"
export MEGASCALE_COORDINATOR_ADDRESS="${MULTISLICE_COORDINATOR_ADDRESS}:${MEGASCALE_PORT}"
export MEGASCALE_NUM_SLICES="${MULTISLICE_NUM_SLICES}"
export MEGASCALE_SLICE_ID="${slice_id}"
export MEGASCALE_PORT
export GLIBC_TUNABLES=glibc.pthread.rseq=0
export PYTHONUNBUFFERED=1

host_label="${node_name} (${slice_pool}, slice ${slice_id}/${MULTISLICE_NUM_SLICES})"
"$@" 2>&1 | sed -u "s|^|HOST ${host_label}: |"
