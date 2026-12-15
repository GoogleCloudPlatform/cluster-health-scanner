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

import base64
import inspect
import os

from ramble.appkit import *

_APP_DIR = os.path.dirname(
    os.path.abspath(inspect.getfile(inspect.currentframe()))
)

with open(os.path.join(_APP_DIR, "run_multislice.sh"), "r") as f:
    _RUN_MULTISLICE_B64 = base64.b64encode(f.read().encode("utf-8")).decode(
        "utf-8"
    )


class TpuDcnCollectives(ExecutableApplication):
    """TPU collectives across slices over the data center network (DCN).

    Runs the multi-slice DCN collectives of the JAX accelerator-microbenchmarks
    suite on every host of the experiment's slices.
    """

    name = "tpu-dcn-collectives"
    maintainers("shivambansl")
    tags("diagnostics", "tpu", "collectives", "dcn")

    variable(
        "benchmarks_yaml_escaped",
        default="",
        description="YAML content for benchmarks configuration (escaped for printf)",
    )
    variable(
        "config_file",
        default="{experiment_run_dir}/chs_tpu_dcn_collectives.yaml",
        description="Path to config file",
    )
    variable(
        "multislice_node_roles",
        default="",
        description="Comma-separated node=slice:worker assignments",
    )
    variable(
        "multislice_slice_hosts",
        default="",
        description="Semicolon-separated slice=address,... lists in worker order",
    )
    variable(
        "multislice_slice_pools",
        default="",
        description="Semicolon-separated slice=node pool assignments",
    )
    variable(
        "multislice_coordinator_address",
        default="",
        description="Address of worker 0 of slice 0",
    )
    variable(
        "multislice_num_slices",
        default="",
        description="Number of slices the experiment spans",
    )
    variable(
        "megascale_port",
        default="8081",
        description="Port of the MegaScale coordinator",
    )

    executable(
        "execute",
        template=[
            "printf '%b' '{benchmarks_yaml_escaped}' | tee {config_file}",
            "(echo '"
            + _RUN_MULTISLICE_B64
            + "' | base64 -d > run_multislice.sh)",
            "MULTISLICE_NODE_ROLES='{multislice_node_roles}'"
            " MULTISLICE_SLICE_HOSTS='{multislice_slice_hosts}'"
            " MULTISLICE_SLICE_POOLS='{multislice_slice_pools}'"
            " MULTISLICE_COORDINATOR_ADDRESS={multislice_coordinator_address}"
            " MULTISLICE_NUM_SLICES={multislice_num_slices}"
            " MEGASCALE_PORT={megascale_port}"
            " bash run_multislice.sh tpums benchmark run-config {config_file}",
        ],
        use_mpi=False,
    )

    workload("dcn_all_reduce", executables=["execute"])

    figure_of_merit_context(
        "params",
        regex=r"HOST (?P<node>\S+) \((?P<node_pool>[^,\s]+), slice \d+/\d+\): Running \[\d+/\d+\] dcn_all_reduce \(dim_(?P<matrix_dim>\d+)\S*\)",
        output_format="{node},{node_pool},{matrix_dim}",
    )

    figure_of_merit(
        "Bandwidth per host (median)",
        fom_regex=r".*Success \[\d+/\d+\] dcn_all_reduce\. Metrics: .*'xprof_bandwidth_per_host_gbps': (?:np\.float64\()?(?P<bandwidth>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\)?",
        group_name="bandwidth",
        units="Gbps",
        contexts=["params"],
    )

    figure_of_merit(
        "Wall-clock Bandwidth per host (median)",
        fom_regex=r".*Success \[\d+/\d+\] dcn_all_reduce\. Metrics: .*'wall_clock_bandwidth_per_host_gbps': (?:np\.float64\()?(?P<bandwidth>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\)?",
        group_name="bandwidth",
        units="Gbps",
        fom_type=FomType.INFO,
        contexts=["params"],
    )

    figure_of_merit(
        "Shard Size per Device",
        fom_regex=r".*Success \[\d+/\d+\] dcn_all_reduce\. Metrics: .*'shard_size_mib': (?:np\.float64\()?(?P<size>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\)?",
        group_name="size",
        units="MiB",
        fom_type=FomType.INFO,
        contexts=["params"],
    )

    figure_of_merit(
        "Transfer Size per Device",
        fom_regex=r".*Success \[\d+/\d+\] dcn_all_reduce\. Metrics: .*'transfer_size_per_device_mib': (?:np\.float64\()?(?P<size>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\)?",
        group_name="size",
        units="MiB",
        fom_type=FomType.INFO,
        contexts=["params"],
    )

    figure_of_merit(
        "Time Taken (median)",
        fom_regex=r".*Success \[\d+/\d+\] dcn_all_reduce\. Metrics: .*'xprof_p50_ms': (?:np\.float64\()?(?P<time>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\)?",
        group_name="time",
        units="ms",
        fom_type=FomType.INFO,
        contexts=["params"],
    )
