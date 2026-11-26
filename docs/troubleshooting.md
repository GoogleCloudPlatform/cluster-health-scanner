# Troubleshooting

## ERROR: The caller doesn't have permission to access the project ...

The active identity is unauthenticated, has expired credentials, or lacks IAM permissions on the project or bucket. This is common when a default Compute Engine service account is in use.

To use your own Application Default Credentials instead of the default service account:

```bash
gcloud auth application-default login
```

To authenticate `gcloud` (and GKE cluster access) with your user identity:

```bash
gcloud auth login --no-browser
```

## Resources left behind after CHS was killed

On Kubernetes, the `chs` process must stay running for the duration of a run. If it was terminated before cleanup, run `chs cancel <RUN_ID>` (or `chs cancel --all`) to remove the leftover jobs and release the nodes.

## CHS runs in a container without access to the host

In standalone mode, the CHS container must share the VM's PID namespace and see its filesystem. Start it with `--privileged --pid=host -v /:/host`. See [Option 2: Container image](../README.md#option-2-container-image).

## TPUs are busy: ... / GPUs are busy: ...

In standalone mode, another process on the VM is using the TPUs or GPUs. Wait for it to finish or stop it, then rerun `chs`.

## No valid nodes remain available for testing. Skipped node ...: Docker is unusable: ...

In standalone mode on a GPU VM, CHS could not reach the VM's Docker daemon. Install Docker on the VM and start it. Without the CHS container, run `chs` as a user in the `docker` group, as root, or as a user with passwordless `sudo`. The message lists each command CHS tried and why it failed.

## No valid nodes remain available for testing. Skipped node ...: NVIDIA driver is unusable: ...

In standalone mode on a GPU VM, `nvidia-smi` failed or CHS could not give containers the NVIDIA driver. Check that `nvidia-smi` works on the VM; if it doesn't, the driver is not installed or not loaded. If the message names a staging error, CHS could not copy the driver's libraries into `/var/lib/chs` (or `~/.cache/chs` when not root); check that directory is writable and has free space.

## Could not pull image ...

In standalone mode on a GPU VM, CHS pulls each test's image before the first test starts. Tests whose image could not be pulled fail with the pull error; the other tests still run. Check that the VM can reach the registry in the error (Docker Hub or `nvcr.io`), or pull the image on the VM with `docker pull` and rerun `chs`.

## The memlock limit is ... bytes; native TPU tests need root or an unlimited memlock limit

In standalone mode on a TPU VM, run CHS as root or raise the limit with `ulimit -l unlimited` before running `chs`.

## Python 3.12 is not available

`pip install` fails with `Package 'chs' requires a different Python` when `python3` is older than 3.12. Create a Python 3.12 environment with `uv` (no root needed):

```bash
python3 -m venv uv-venv
uv-venv/bin/pip install uv
uv-venv/bin/uv venv --python 3.12 chs-venv
source chs-venv/bin/activate
uv-venv/bin/uv pip install git+https://github.com/GoogleCloudPlatform/cluster-health-scanner.git
```

## The TPU test dependencies are not installed

In standalone mode on a TPU VM, CHS runs the TPU tests from its own Python environment, and installs their dependencies only on Linux x86_64 with Python 3.12. Reinstall CHS in a Python 3.12 environment (see [Python 3.12 is not available](#python-312-is-not-available)), or use the container image.

## chs configure storage gcs fails

The bucket must already exist and the active identity must have write access to it. CHS does not create buckets.

## This Slurm cluster has TPU nodes, but ... do not include 'tpu'

Check `scontrol show config`. Both `JobSubmitPlugins` and `GresTypes` must include `tpu`. See [TPU on Slurm](../README.md#tpu-on-slurm).

## TPU slice ... is incomplete

CHS skips the entire static slice, including single-host tests. Target every node in the slice and wait until all are idle. If CHS can't identify the slice, check `scontrol show topoconf` and `sinfo -N -o '%N|%P|%t|%f|%G'`. One eligible partition must hold the whole block. Its nodes must agree on TPU type, chips per node and shape feature (for example `v6e_2x4`), and the chip count must match the shape.

## Dynamic TPU partition(s) ... require `--layout=<type>=<shape>`

A plain `chs run` skips dynamic TPUs or stops if only dynamic TPUs are available. Specify a [target and layout](../README.md#dynamic-tpu-nodesets), for example `chs run --partitions tpu-dyn --layout v6e=2x4`. Match the TPU type in the Slurm GRES and choose a supported shape that fits within one nodeset. Omit `--layout` on static partitions.

## No TPU slice came up

If no slice starts, CHS exits without a report. If others start, look for `DEADLINE` on tests whose slice failed to start.

- `NOT_SCHEDULED`: Check the reported Slurm reason or `AdminComment` for partition, account or QOS limits, or `squeue -p <partition>` if nodes are busy. On dynamic partitions, check quota and capacity if VM creation failed or the job was requeued at `ResumeTimeout`.

Static partitions allow 5 minutes (`BOOT_MARGIN_SEC = 300` s) for a slice job to start. Dynamic partitions allow `SuspendTimeout + ResumeTimeout + 5` minutes (defaults: `ResumeTimeout = 1200` s, `SuspendTimeout = 0` s, so 25 minutes), with no separate busy-wait grace period. Each slice job requests 35 minutes for `lite`, 59 for `standard` or 92 for `--tests` (including setup); Slurm enforces partition `MaxTime`. After cancellation during boot, nodes may stay in `idle#` until `ResumeTimeout`.

## Enroot can't start the CHS container on TPU7x Slurm nodes

On Ubuntu 24.04, ask the cluster administrator to check whether AppArmor allows Enroot to create unprivileged user namespaces.

## CHS-PREFLIGHT FAILED in the log of a TPU test on Slurm

Each host must open at least 4 VFIO devices on v6e or 8 on TPU7x through either `/dev/vfio/devices` with `/dev/iommu` or `/dev/vfio/<N>` with `/dev/vfio/vfio`. If too few devices appear, check the TPU driver and `/dev/vfio` mount. If devices appear but cannot be opened, check permissions, Slurm device restrictions and other processes using the TPUs. A limited memlock triggers a warning, not a failed check.
