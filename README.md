# Cluster Health Scanner (CHS)

Cluster Health Scanner (CHS) is an end-to-end diagnostic tool for evaluating the health, performance, and reliability of TPU and GPU hardware. It abstracts away the underlying infrastructure so that the same tool runs natively on Kubernetes (including Google Kubernetes Engine (GKE)), Slurm, and standalone TPU and GPU VMs, with a unified, deterministic approach to hardware validation.

> **Note:** Looking for the legacy v1 (`cluster_diag` / Helm `health_runner`) implementation? It is preserved under the [`legacy-archive`](https://github.com/GoogleCloudPlatform/cluster-health-scanner/tree/legacy-archive) tag.

## Why use CHS

- **Unified:** One tool, one set of commands, and one report format for TPUs and GPUs, including day-zero support for next-generation architectures.
- **Multiple environments:** Native support for Kubernetes, Slurm, and standalone TPU and GPU VMs. CHS automatically detects the scheduler and accelerator (machine type), so you don't need to specify them.
- **Scalable validation:** Scales seamlessly from isolating single-host faults to validating multi-node topologies and the networking between them.
- **Slicing support:** CHS tests static and dynamic TPU slices on Kubernetes and Slurm.
- **Safe by default:** Preflight checks validate the targets, and CHS tests only idle nodes, so running workloads aren't disrupted.
- **Clear verdicts:** CHS compares each metric with a precalibrated baseline for the accelerator and reports a clear health status for every test result instead of raw logs.
- **Extensible:** Plug-in architecture that lets users [add their own tests](docs/test-development.md).

## How CHS works

A run goes through three stages:

1. **Preflight.** Validates the target environment and selects only idle nodes with the same accelerator.
2. **Execution.** Runs the selected diagnostic tests across the target nodes.
3. **Evaluation and reporting.** Compares collected metrics with the [baseline thresholds](src/chs/platforms/README.md) for the accelerator and generates a human-readable **health report** (`bill_of_health.html` for GPUs, `bill_of_health.pdf` for TPUs) and a machine-readable **Bill of Health** (`bill_of_health.json`).

Sample interactive health report (`bill_of_health.html`):

![Sample interactive health report](docs/sample-health-report.png)

### Limitations

- Multiple TPU slices can be tested in parallel in a single run, with a **max** topology per slice of `4x4x4` on TPU7x (or larger via `--superslice` across dynamic `4x4x4` cube pools in the same SuperPod) and `16x16` on TPU v6e.
- On **Slurm**, CHS tests each TPU slice independently. Cross-slice tests are not supported.
- [Dynamic TPU partitions on Slurm](#dynamic-tpu-nodesets) require an explicit target and `--layout`. A plain `chs run` never boots dynamic TPU VMs.

## Installation

Install CHS using either the Python package or the container image on the machine that runs the tests — **any machine with a kubeconfig** for Kubernetes, the **controller or login node** for Slurm, or **the TPU or GPU VM itself** for standalone mode (see [Where to run](#where-to-run) for environment setup).

### Option 1: Python package

> **Note:** Supported on **Kubernetes**, **Slurm**, and **standalone TPU and GPU VMs**. Requires [Python 3.12+](https://www.python.org/downloads/) and [`git`](https://git-scm.com/downloads). If your `python3` is older, see [Troubleshooting](docs/troubleshooting.md#python-312-is-not-available).
> - Standalone TPU VMs need **Python 3.12** exactly (not 3.13+) on x86_64: on other versions, CHS installs without the TPU test dependencies.

```bash
python3 -m venv chs-venv
source chs-venv/bin/activate
pip install git+https://github.com/GoogleCloudPlatform/cluster-health-scanner.git
```

To install a specific release from [GitHub Releases](https://github.com/GoogleCloudPlatform/cluster-health-scanner/releases) (for example, `v0.3.0`), append `@<VERSION>`:

```bash
pip install git+https://github.com/GoogleCloudPlatform/cluster-health-scanner.git@v0.3.0
```

### Option 2: Container image

> **Note:**
> - Requires [Docker](https://docs.docker.com/engine/install/).
> - On a standalone TPU or GPU VM running **Container-Optimized OS (COS)**, this is the only supported way to run CHS.
> - Not supported on **Slurm**; use the Python package.

Pull the container image:

```bash
docker pull us-docker.pkg.dev/gce-ai-infra/chs/chs:latest
```

To use a specific release from [GitHub Releases](https://github.com/GoogleCloudPlatform/cluster-health-scanner/releases) (for example, `v0.3.0`), replace `:latest` with the version without the `v` here and in the `chs` alias below:

```bash
docker pull us-docker.pkg.dev/gce-ai-infra/chs/chs:0.3.0
```

Define a `chs` alias so that `chs` commands can be run directly:

- **Kubernetes:** Mounts your `kubeconfig` and `gcloud` configuration read-only, persists run state in `chs-local-state`, and writes outputs to `./chs-output`:
  ```bash
  alias chs='docker run --rm -it --network host \
    -v ~/.kube:/workspace/.kube:ro \
    -v ~/.config/gcloud:/workspace/.config/gcloud:ro \
    -v chs-local-state:/workspace/.local/share \
    -v "$(pwd)/chs-output":/workspace/chs-output \
    us-docker.pkg.dev/gce-ai-infra/chs/chs:latest'
  ```
- **Standalone (TPU or GPU VM):** Grants access to the VM's TPU or GPU devices, its Docker daemon, and host PID namespace, persists run state in `chs-local-state`, and writes outputs to `./chs-output`:
  ```bash
  alias chs='docker run --rm -it --privileged --pid=host \
    -v /:/host \
    -v chs-local-state:/workspace/.local/share \
    -v "$(pwd)/chs-output":/workspace/chs-output \
    us-docker.pkg.dev/gce-ai-infra/chs/chs:latest'
  ```

## Where to run

Where you run CHS depends on the environment that you're testing:

- **Kubernetes:** Run CHS from **any machine with a kubeconfig** for the cluster, such as your **local machine** or **Cloud Shell**. Authenticate and fetch cluster credentials before running:
  ```bash
  gcloud auth application-default login
  gcloud container clusters get-credentials <cluster_name> --location <region_or_zone> --project <project_id>
  ```
- **Slurm:** Run CHS on the **Slurm controller or login node**, where `sinfo` and `sbatch` are available. Configure **Enroot credentials** on the cluster so nodes can pull diagnostic test images from `us-docker.pkg.dev`:
  ```bash
  gcloud auth configure-docker us-docker.pkg.dev
  mkdir -p ~/.enroot
  cat <<EOF > "${HOME}/.enroot/.credentials"
  machine us-docker.pkg.dev login oauth2accesstoken password $(gcloud auth application-default print-access-token)
  EOF
  ```
  For TPUs, see [TPU on Slurm](#tpu-on-slurm).
- **Standalone (TPU VM):** Run CHS **directly on the TPU VM**, which must expose TPU devices under `/dev/vfio`. Run as `root` or raise the **memlock limit** (`ulimit -l unlimited`) before running native TPU tests.
- **Standalone (GPU VM):** Run CHS **directly on the GPU VM**, which needs the **NVIDIA driver** loaded (GPU devices under `/dev/nvidia<n>`) and **Docker**. Each test runs in a container on the VM's Docker daemon, which CHS reaches as `docker` or `sudo -n docker` (from the CHS container, with the VM's own `docker` CLI). Containers get the GPUs through the NVIDIA container runtime if Docker has it, otherwise through the VM's driver. CHS pulls the test images (from Docker Hub and `nvcr.io`) before the first test starts. On a single GPU VM, CHS runs `nvidia-smi`, `dcgm`, `gemm` and `stream`; the `nccl-*` tests need Kubernetes or Slurm.

### TPU on Slurm

For TPU v6e and TPU7x, use Google's TPU Slurm images (Slurm 26.05) or Slurm 26.11 or later. Check that:

- `JobSubmitPlugins` and `GresTypes` both include `tpu` in `scontrol show config`.
- Enroot and Pyxis can run the CHS image on the TPU nodes using the credentials above.
- TPU jobs have unlimited memlock (`ulimit -l`). CHS warns if the limit is lower. Before each test, each host must be able to open its VFIO devices (4 on v6e, 8 on TPU7x). See [troubleshooting](docs/troubleshooting.md#chs-preflight-failed-in-the-log-of-a-tpu-test-on-slurm).

CHS submits one Slurm job per complete slice. Per-host and multi-host [TPU tests](src/chs/tests/README.md#tpu-tests) run as `srun` steps as soon as that slice starts, without waiting for other slices. Static partitions also support tiered suites, with a separate job per participating slice in each tier.

**Static slices** use existing VMs. Run `chs run --partitions tpu-static` without `--layout`: Slurm's block topology fixes the shape. CHS skips the entire slice if it can't verify the block or if any node is busy, unavailable or not targeted. This applies even to single-host tests.

For both static and dynamic slices, if only some submitted jobs start, CHS continues with those slices. The report marks tests on slices that failed to start as `DEADLINE` with reason `NOT_SCHEDULED`. If no slice starts, CHS exits with an error and no report.

#### Dynamic TPU nodesets

Target dynamic nodes (`tpu_dynamic`) with one of `--partitions`, `--nodes` (individual names) or `--nodelists` (Slurm ranges). Pass `--layout=<type>=<shape>` matching the nodes' TPU type, for example `tpu7x=2x2x2` or `v6e=2x4`. Run static and dynamic nodes separately. Dynamic partitions support `lite`, `standard` and `--tests`, but not tiered suites.

To fill a partition with two-VM slices, or boot just one on two named slots:

```bash
chs run --partitions tpu-dyn --layout tpu7x=2x2x2
chs run --nodelists 'mycluster-tpudyn-[0-1]' --layout tpu7x=2x2x2
```

CHS fits as many complete slices as possible within each targeted nodeset and skips leftover slots. You can target multiple partitions of the same machine type, for example `--partitions p1,p2`. Review the planned boots and idle slots per partition before confirming. Slurm boots the VMs for each job and handles power-down when it ends.

### Required IAM roles (Google Cloud)

| Role | Required for | Purpose |
| --- | --- | --- |
| **Kubernetes Engine Developer** (`roles/container.developer`) | **Kubernetes** | Create and clean up diagnostic jobs and resources on the cluster. |
| **Compute Viewer** (`roles/compute.viewer`) | **Kubernetes**, **Slurm** | Read Compute Engine node metadata and topology. |
| **Storage Object Admin** (`roles/storage.objectAdmin`) | **Optional** (GCS bucket) | Upload result artifacts when GCS storage is configured. |

## Quickstart

> **Tip:** Append `--help` to any command for detailed usage, or see the [CLI reference](docs/cli.md) for all commands and options.

### 1. List suites and tests

List the predefined suites and the individual tests:

```bash
chs list suites
chs list tests
```

### 2. Run diagnostics

Run a suite (`lite` or `standard`) on your cluster, TPU VM, or GPU VM:

- **Kubernetes:**

  ```bash
  chs run --nodepools=NODE_POOL_NAMES --suite=lite
  ```

  To combine multiple dynamic TPU7x `4x4x4` node pools in the same SuperPod into a single superslice:

  ```bash
  chs run --superslice
  chs run --superslice --nodepools=np-a,np-b
  ```

- **Slurm:**

  ```bash
  chs run --partitions=PARTITION_NAMES --suite=lite
  ```

- **Standalone (TPU or GPU VM):**

  ```bash
  chs run --suite=lite
  ```

To run individual tests instead of a suite, use `--tests`:

```bash
chs run --nodepools=NODE_POOL_NAMES --tests=tpu-info,tpu-hbm
```

Replace the following:

- `NODE_POOL_NAMES`: a comma-separated list of the Kubernetes node pools to test.
- `PARTITION_NAMES`: the Slurm partitions to test.

### 3. View results

Print the locations of a run's health report (`bill_of_health.html` for GPUs, `bill_of_health.pdf` for TPUs) and Bill of Health (`bill_of_health.json`):

```bash
chs results
```

### Optional: Cancel a run

Cancel your most recent run, stopping its jobs and cleaning up its resources:

```bash
chs cancel
```

## Telemetry

CHS sends anonymous usage metrics to help improve the tool. It doesn't collect personally identifiable information (PII). Telemetry is on by default; run `chs configure telemetry disable` or set `CHS_TELEMETRY=0` to opt out. See [Telemetry](docs/telemetry.md) for what is sent.

## Documentation

- [CLI reference](docs/cli.md)
- [Tests and suites](src/chs/tests/README.md)
- [Machine types and thresholds](src/chs/platforms/README.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Telemetry](docs/telemetry.md)

## Support

See [SUPPORT.md](SUPPORT.md) for how to report bugs and ask questions.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/development.md](docs/development.md). For adding your own test, see the [Test development guide](docs/test-development.md).
