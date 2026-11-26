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

set -euo pipefail
export LC_ALL=C

expected="$1"
host="${SLURMD_NODENAME:-$(hostname)}"
dev="${CHS_DEV_ROOT:-}/dev"

can_open() {
  [[ -c "$1" ]] && (exec 3<>"$1") 2>/dev/null
}

count_usable() {
  local device usable=0
  for device in "$@"; do
    if can_open "${device}"; then
      usable=$((usable + 1))
    fi
  done
  echo "${usable}"
}

shopt -s nullglob
cdevs=("${dev}"/vfio/devices/vfio[0-9]*)
groups=("${dev}"/vfio/[0-9]*)
usable_cdevs=0
if ((${#cdevs[@]} > 0)) && can_open "${dev}/iommu"; then
  usable_cdevs=$(count_usable "${cdevs[@]}")
fi
usable_groups=0
busy_groups=0
if ((${#groups[@]} > 0)) && can_open "${dev}/vfio/vfio"; then
  for device in "${groups[@]}"; do
    [[ -c "${device}" ]] || continue
    if err=$( (exec 3<>"${device}") 2>&1 ); then
      usable_groups=$((usable_groups + 1))
    elif [[ "${err}" == *"Device or resource busy"* ]]; then
      busy_groups=$((busy_groups + 1))
    fi
  done
fi

memlock="$(ulimit -l)"
echo "CHS-PREFLIGHT host=${host} expected=${expected}" \
  "iommufd_devices=${#cdevs[@]} iommufd_usable=${usable_cdevs}" \
  "group_devices=${#groups[@]} group_usable=${usable_groups}" \
  "memlock=${memlock}"

if [[ "${memlock}" != "unlimited" ]]; then
  echo "CHS-PREFLIGHT WARNING host=${host}: memlock limit is ${memlock} KiB," \
    "not unlimited; TPU runtimes may fail to map device memory." >&2
fi
if ((busy_groups == 0 && (usable_cdevs >= expected || usable_groups >= expected))); then
  exit 0
fi
if ((${#cdevs[@]} < expected && ${#groups[@]} < expected)); then
  echo "CHS-PREFLIGHT FAILED host=${host}: found ${#cdevs[@]} VFIO" \
    "devices and ${#groups[@]} VFIO groups, expected ${expected}. Check" \
    "the TPU driver and that the job mounts /dev/vfio." >&2
  exit 1
fi
echo "CHS-PREFLIGHT FAILED host=${host}: the job can open only" \
  "${usable_cdevs} VFIO devices (with /dev/iommu) and ${usable_groups}" \
  "VFIO groups (with /dev/vfio/vfio), expected ${expected}. Check that the" \
  "job requests --gres=tpu, that the Slurm device cgroup allows the TPUs," \
  "the device permissions, and that no leftover process holds a TPU." >&2
exit 1
