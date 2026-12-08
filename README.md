<p align="center">
  <img src="documentation/wastewise-logo.svg" alt="WasteWise logo" width="80" height="96">
</p>

# WasteWise AI — Location-Based Recycling Assistant

## Overview

WasteWise is a local Gradio application for image-based waste classification and Gainesville/UF disposal guidance.
It uses the selected unweighted EfficientNet-B0 checkpoint to classify cardboard, glass, metal, paper, plastic, and trash.

Predictions below the provisional **85% confidence threshold** are withheld. Accepted predictions still require item confirmation and condition questions before guidance is provided.
Softmax confidence is uncalibrated; a confident material prediction does not establish recycling eligibility. Pilot bin inventories are user supplied, not independently verified.

## Repository Structure

| Path | Purpose |
| --- | --- |
| [`src/main.py`](src/main.py) | Application entry point and metrics instrumentation |
| [`src/models/`](src/models/README.md) | Saved experiments and selected checkpoint in `efficientnet_b0/baseline_seed42_5epochs/` |
| [`src/data/`](src/data/) | Runtime rules workbook and six attributed [sample images](src/data/samples/README.md) |
| [`src/utils/`](src/utils/), `src/data_preparation.py`, `src/data_splitting.py` | Experiment utilities and checksum-bound data preparation tools |
| [`src/requirements.txt`](src/requirements.txt) | Pinned direct dependencies for the Linux CPU container |
| [`deployment/`](deployment/) | Dockerfile and Compose configuration |
| [`monitoring/`](monitoring/) | Prometheus configuration and portable Grafana dashboard JSON |
| [`notebooks/`](notebooks/), [`manifests/`](manifests/), [`provenance/`](provenance/) | Saved analyses, data records, and historical evidence |
| [`tests/`](tests/), [`item_level_review/`](item_level_review/README.md) | Existing checks and manual review tools |
| [`README.md`](README.md), [`.gitignore`](.gitignore), [`.dockerignore`](.dockerignore) | Project instructions and Git/build exclusions |

The app's selected checkpoint, model metadata, rules workbook, and samples are tracked. Original datasets and other model checkpoints are excluded; they are unnecessary for running the app.

## Getting Started

The entry point is **`src/main.py`**. Clone the complete repository, then choose local Python or Docker:

```bash
git clone https://github.com/dspedrazag/WasteWise.git
cd WasteWise
```

<a id="python-dependencies"></a>

**Local Python (macOS or Linux):** install Python 3.13 first, then create an environment from the repository root:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

On **macOS**, install the documented runtime versions:

```bash
python -m pip install \
  torch==2.14.1 torchvision==0.29.1 numpy==2.5.3 pandas==3.0.6 \
  Pillow==12.3.0 matplotlib==3.11.2 gradio==6.31.0 \
  openpyxl==3.1.5 prometheus-client==0.26.0
```

On **Linux**, use the CPU requirements instead:

```bash
python -m pip install -r src/requirements.txt
```

Launch from the repository root:

```bash
python src/main.py
```

Open the Gradio URL printed in the terminal; metrics are at `http://127.0.0.1:8000/metrics`. Stop with **Ctrl+C**.
Upload an image from `src/data/samples/` and follow the item/condition questions. The [sample guide](src/data/samples/README.md) lists three accepted and three withholding examples from saved results.

**Docker (application plus monitoring):** install and start Docker Desktop, or Docker Engine with Compose on Linux. From the repository root:

```bash
docker compose -f deployment/docker-compose.yml up -d --build
docker compose -f deployment/docker-compose.yml ps
```

Open [WasteWise](http://localhost:7860), [Prometheus](http://localhost:9090), and [Grafana](http://localhost:3000).
Run either the local app or the Compose stack for a demonstration; Compose monitoring targets the containerized app.
To stop the stack while keeping monitoring data, run `docker compose -f deployment/docker-compose.yml down` without `-v`.

## Demo

**Pending:** the demonstration video and its link will be added separately.

## Deployment

Docker Compose is the reproducible deployment path for this local, CPU-only prototype. It builds the app from the repository root and starts Prometheus and Grafana alongside it.
The model run directory and rules workbook are mounted read-only from `src/models/` and `src/data/`; keep the complete checkout together.

The Compose project is `wastewise`. Named volumes `wastewise_grafana_data` and `wastewise_prometheus_data` retain dashboards, settings, and monitoring history across ordinary restarts.
Services bind to localhost. Uploaded images use temporary storage; monitoring records aggregate metrics without image, filename, or user labels.

The container uses Python 3.13, Prometheus `v3.16.0`, and Grafana `13.3.1`. Direct Python dependencies are pinned; transitive packages and the Python base-image patch are not fully locked.
Clean-clone validation on **December 8, 2026**, at commit `a2d491b` passed a fresh macOS Python installation, local and isolated Docker sample workflows, Prometheus scraping, and Grafana dashboard import with all five panels saved and displaying data.
Docker reused cached build layers; a cache-free Linux dependency installation was not tested. Grafana logged metadata/schema errors, quota HTTP 501 responses, and manifest warnings without blocking the tested import, saving, or display.
This was a smoke test: it did not cover the full test suite, every sample/rule branch, restart persistence, or other OS/CPU targets. The existing stack and volumes were preserved.

For startup problems, run `docker compose -f deployment/docker-compose.yml logs --tail=50 wastewise prometheus grafana`.

## Monitoring

Prometheus scrapes `wastewise:8000/metrics` every five seconds. Check [Targets](http://localhost:9090/targets) for an **UP** WasteWise target; if it is down, inspect the app logs and Compose network/configuration.

**Import the existing dashboard into a fresh Grafana instance:**

1. Sign in at [Grafana](http://localhost:3000). On a fresh volume, the initial username/password are `admin`/`admin`; set a new password when prompted. Existing volumes retain their credentials. See [Grafana sign-in](https://grafana.com/docs/grafana/latest/setup-grafana/sign-in-to-grafana/).
2. Under **Connections → Add new connection**, select **Prometheus**, add a data source named `prometheus`, set its server URL to `http://prometheus:9090`, and select **Save & test**. This hostname is the Compose service address.
3. Open **Dashboards → New → Import dashboard** and upload [`monitoring/grafana/dashboard.json`](monitoring/grafana/dashboard.json). It is a **V2 Resource JSON** export for another instance; use the Grafana version supplied by Compose.
4. Map the Prometheus reference to your `prometheus` data source, then select **Import**. The saved dashboard is titled **Average Inference Latency.** and contains five panels. See [Grafana import instructions](https://grafana.com/docs/grafana/latest/visualizations/dashboards/build-dashboards/import-dashboards/).
5. Run a sample through WasteWise and refresh the dashboard. Automatic refresh is disabled in the export. If the existing dashboard is already present in a retained volume, use it directly.

| Dashboard metric | What it tells you and when to act |
| --- | --- |
| Average inference latency (ms) | `1000 × sum(duration_sum) / sum(duration_count)` from `wastewise_inference_duration_seconds`: mean model-call and softmax time since app start, excluding decoding, preprocessing, and queue time. Investigate sustained increases relative to normal use by checking CPU load and app logs. |
| Prediction count | Sum of `wastewise_predictions_total`, including below-threshold predictions. If it stops increasing during new scans, check image validation and inference errors. |
| Predicted materials (bar gauge) | `wastewise_predictions_total` grouped by material. An unexpected shift calls for reviewing input examples; these counts do not measure classification accuracy. |
| Withholding count | `wastewise_withholding_total`: events caused by low confidence, rejected material, or unsupported guidance. Frequent increases warrant reviewing photo quality, selected items, and supported rules. |
| Withholding rate (%) | `100 × withheld / (withheld + guidance)` from `wastewise_decisions_total`, counting the first completed outcome per scan. A persistently high share suggests reviewing input quality and scope coverage; it is not an error-rate estimate. |

Counters reset when the app restarts. Latency is undefined before inference; the withholding percentage is undefined before a completed decision.
Incomplete scans and processing errors are excluded from the decision denominator. Withholding events are separate from completed decisions and must not be used as that percentage's numerator.
These are manual review signals; dashboard color thresholds are not validated alert limits. Exact queries and panel settings are preserved in the exported JSON.

## Documentation

- **Project proposal / course template:** [AI System Project Proposal (PDF)](documentation/Milestones5%266_Final_WasteWise-2.pdf).
- **Final project report:** [WasteWise AI Final Project Report (PDF)](documentation/WasteWiseAI.pdf).
- [Dataset exploration and confidence analysis](notebooks/playground.ipynb), including the existing external-image results.
- Model notebooks: [MobileNetV3](notebooks/01_mobilenetv3.ipynb), [ResNet18](notebooks/02_resnet18.ipynb), [EfficientNet-B0](notebooks/03_efficientnetb0.ipynb), and [weighted-loss follow-up](notebooks/05_efficientnetb0_weighted_loss.ipynb).
- [Model comparison and selection](notebooks/04_model_comparison.ipynb) and [application prototype/workflow validation](notebooks/06_wastewise_app_prototype.ipynb).
- [Experiment setup and saved artifacts](src/models/README.md), [confidence-test provenance](data/confidence_test/README.md), [sample attribution](src/data/samples/README.md), and [manual review guide](item_level_review/README.md).

Notebooks retain their saved outputs for viewing without execution. Full notebook reruns require the original datasets and the documented experiment environment; the app does not.

## Version Control

Changes are recorded in descriptive Git commits. Source, configuration, completed notebooks, saved results, the selected model, and attributed samples are tracked.
Development was carried out directly on `main`, with changes reviewed and approved before committing.
`.gitignore` excludes original datasets, other checkpoints, caches, environments, secrets, and local artifacts. Preserve notebook outputs and recorded experiment evidence when making changes.

**AI assistance:** OpenAI Codex assisted with repository review and restructuring, path/configuration updates, Docker troubleshooting, verification checks, sample preparation, Git operations, and documentation under the author's direction and approval.
ChatGPT also assisted with planning, troubleshooting, and documentation review.
Reported experimental results come from saved executed runs; assistance with documentation and checks does not constitute new model evaluation.

## Scope and Limitations

Cloud hosting, Kubernetes, automated retraining, and automated dashboard/data-source provisioning are outside this local prototype's scope. Docker Compose and manual Grafana import are sufficient for the current deployment.
The trained model, runtime assets, sample data, Docker, Prometheus, Grafana, and project PDFs are included. The demonstration video remains pending.
