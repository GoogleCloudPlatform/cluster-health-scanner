#!/bin/bash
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

set -u

out_dir=$(mktemp -d "$PWD/chs-srun-tasks.XXXXXXXX") || exit 1

args=()
for arg in "$@"; do
  if [[ -e "${CHS_IOMMU_DEV:-/dev/iommu}" && $arg == --container-mounts=* && $arg != *"/dev/iommu"* ]]; then
    arg+=",/dev/iommu:/dev/iommu"
  fi
  args+=("$arg")
done

put() { printf '%s\n' "$1" >"$2.tmp" && mv "$2.tmp" "$2"; }

diag() {
  grep -qiE "$1" "$out_dir/srun.err" 2>/dev/null ||
    grep -qiE "^(srun|slurmstepd):.*($1)" "$out_dir"/*.out 2>/dev/null
}

finish() {
  local code=$1 prev=0 err="" f
  trap '' TERM INT
  : >"$out_dir/.sync" 2>/dev/null || true
  [[ -s .chs_step_exit ]] && prev=$(<.chs_step_exit)
  [[ $prev =~ ^[0-9]+$ ]] || prev=0
  ((prev == 0 || got_sig || (prev != 130 && prev != 143 && code > prev))) && put "$code" .chs_step_exit
  if ((code != 0)); then
    [[ -e .chs_step_err ]] && err=$(<.chs_step_err)
    if diag 'node failure|unable to contact slurmd|communication connection failure'; then
      put node_fail .chs_step_err
    elif [[ $err != node_fail ]] && diag 'due to time limit'; then
      put timeout .chs_step_err
    elif [[ -z $err ]] && ((code == 130 || code == 143)) && {
      diag 'step .* cancelled|force terminated' ||
        { ((got_sig)) && diag 'job step aborted'; }
    }; then
      put aborted .chs_step_err
    fi
  fi
  [[ -s $out_dir/srun.err ]] &&
    sed -E '/Terminating StepId|Job step aborted|CANCELLED AT/,$s/: Killed$/: stopped with the step/' \
      "$out_dir/srun.err" >&2
  for f in "$out_dir"/*.out; do
    [[ -e $f ]] && cat "$f"
  done
  rm -rf "$out_dir"
  exit "$code"
}

srun_pid=""
got_sig=0
on_sig() {
  got_sig=1
  trap '' TERM INT
  if [[ -n $srun_pid ]]; then
    kill -TERM "$srun_pid" 2>/dev/null || true
    local i=0 limit=$(( ${CHS_SRUN_KILL_WAIT:-15} * 2 ))
    while kill -0 "$srun_pid" 2>/dev/null && ((i < limit)); do
      sleep 0.5
      ((i++))
    done
    kill -KILL "$srun_pid" 2>/dev/null || true
    wait "$srun_pid" 2>/dev/null || true
  fi
  finish "$1"
}

trap 'on_sig 143' TERM
trap 'on_sig 130' INT
srun --output="$out_dir/%4t.out" "${args[@]}" 2>"$out_dir/srun.err" &
srun_pid=$!
wait "$srun_pid"
finish "$?"
