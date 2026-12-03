<div align="center">

<img src="assets/banner.png" alt="AffordCraft" width="100%">

<h2 align="center">AffordCraft: Scalable Construction of Task-Ready Simulation Assets from Single Images</h2>

<p align="center">
  <b>Haoyun Yang</b><sup>1,2</sup>&emsp;
  <b>Xueyang Zhou</b><sup>1,3</sup>&emsp;
  <b>Ziyi Xie</b><sup>1,4</sup>&emsp;
  <b>Yongchao Chen</b><sup>1,*</sup>
</p>

<p align="center">
  <sup>1</sup>College of AI, Tsinghua University&emsp;
  <sup>2</sup>School of Computer Science, Chongqing University<br>
  <sup>3</sup>School of Cyber Science and Engineering, Huazhong University of Science and Technology<br>
  <sup>4</sup>College of Design and Engineering, National University of Singapore<br>
  <sup>*</sup>Corresponding author
</p>

<h3 align="center">
  <a href="https://affordcraft.github.io/">Project Page</a> |
  <a href="https://arxiv.org/abs/2610.06643">Paper</a> |
  <a href="https://affordcraft.github.io/#film">Film</a> |
  <a href="https://affordcraft.github.io/#library">Library Explorer</a>
</h3>

<p align="center">
  <a href="https://www.python.org/"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-475569?style=flat-square&logo=python&logoColor=white&labelColor=64748b" height="22"/></a>&nbsp;
  <a href="LICENSE"><img alt="License MIT" src="https://img.shields.io/badge/License-MIT-475569?style=flat-square&labelColor=64748b" height="22"/></a>&nbsp;
  <a href="https://developer.nvidia.com/isaac/sim"><img alt="Isaac Sim 5.1" src="https://img.shields.io/badge/Isaac_Sim-5.1-475569?style=flat-square&logo=nvidia&logoColor=76B900&labelColor=64748b" height="22"/></a>&nbsp;
  <a href="https://affordcraft.github.io/"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-475569?style=flat-square&labelColor=64748b" height="22"/></a>
</p>

</div>

## 📰 News

- **2026-12-02** — The updated paper is on arXiv as version 2: [arXiv:2610.06643](https://arxiv.org/abs/2610.06643).
- **2026-12-01** — Added the code, records and data of the updated paper: task readiness of every method (human annotation with its items, images and labels, and an actuation test), the evaluation of the external methods with their native up axis, the selection study, the policy studies on unseen assets, held-out objects and stronger learners, and the conversion used in the real-robot experiments.
- **2026-10-05** — The paper is on arXiv: [arXiv:2610.06643](https://arxiv.org/abs/2610.06643).
- **2026-09-29** — Released the code, the evaluation harness, the external baselines and the analysis scripts; the [project page](https://affordcraft.github.io/) is online.

## ✨ Highlights

<p align="center">
  <img src="assets/teaser.jpg" alt="AffordCraft overview" width="100%">
</p>

<p align="center"><em>AffordCraft builds a task-ready simulation asset from one RGB image and a task instruction by retrieval instead of generation: it locates the object and the part to operate, selects a matching entry from a library of articulated assets, fits it to the image while keeping its parts and joints intact, and accepts the result only if it passes a physical test in simulation.</em></p>

> **Grounding → retrieval → selection → adaptation → physical gate.** A multimodal model (Qwen3-VL-8B-Instruct) turns the full image and the instruction into the object category, the part to operate, the action and the motion family. DINOv2 features rank rendered library entries into a pool of up to twenty candidates. The multimodal model checks each candidate's category, mechanism and subtype against its recorded parts and joints, or abstains. Adaptation scales and places the chosen entry without changing its bodies or joints. The asset is accepted only if it passes `Export ∧ Inertia ∧ Settle ∧ Support ∧ Joint` in Isaac Sim; a failed candidate may receive one repair, then the next eligible candidate is tried.

- 🧩 **Retrieval instead of generation** — parts, joints and physical parameters are modeled and checked once, in the library; construction selects among them instead of estimating them for every image. The image encoder and the multimodal model can be exchanged, and the library grows by adding entries.
- 📸 **Full image, no box or mask** — AffordCraft produces a physically valid asset for **1,713 of 2,000** photographs from 31 categories (85.65%); 1,125 of its accepted assets have a movable joint.
- ✅ **Task-ready, checked by annotators and an actuation test** — annotators who are not authors and an actuation test with a Franka arm in simulation check what the physical test does not: **53.5%** of the labeled inputs yield a task-ready asset of AffordCraft, against 27.5% for the next best method. The annotation items, the images shown to the annotators and all labels are in [`analysis/results/task_readiness/`](analysis/results/task_readiness/).
- ⏱️ **Built once, reused** — with the collision geometry of its library built once and timed-out decompositions cached (the configuration of Table 1), AffordCraft needs 44 s per input at the median on one RTX 5090 and 0.86 GPU-minutes per valid asset. Five generative methods pass on at most 47% of the same photographs and need 6 to 97 times our median GPU time per valid asset; counting every timed input in full, AffordCraft needs 3.5 GPU-minutes per valid asset, against at least 5.4.
- 🧪 **One physical test for every method** — an asset counts only if it exports, carries valid inertia, settles under gravity, rests on real support and keeps valid joints (an entry with a movable joint keeps at least one enabled). Seven external methods are scored by the same test, five of them on all 2,000 inputs.
- 🏙️ **Cluttered images** — on 50 cluttered COCO images, 162 of 237 annotated objects pass the same physical test after automatic detection.
- 📚 **Scales with the library** — growing the library from 141 to 11,372 entries needs no change to the method and raises category coverage from 46% to 100% and the label agreement of category-blind top-1 retrievals from 18% to 51%, while retrieval stays near 50 ms.
- 🤖 **Assets for robot learning** — we build manipulation tasks from the constructed assets, with single objects and in composed scenes; policies trained on scripted demonstrations complete both kinds in simulation from initial states unseen in training. On seven real objects, a Franka Research 3 arm runs the motions taken from our assets and succeeds in 15 of 21 runs with the assets as built and 18 of 21 with the assets scaled to the measured size.

## 🚀 Installation

```bash
git clone https://github.com/AffordCraft/AffordCraft.git
cd AffordCraft
```

The pipeline runs in three processes with different dependencies. The pinned versions are the ones used for the paper; details are in [docs/setup.md](docs/setup.md).

| Environment | Runs | Requirements |
| :-- | :-- | :-- |
| selector (Python 3.10) | grounding, retrieval, selection and orchestration (`scripts/run_pipeline.py`), visual index, object detection | [`requirements/selector.txt`](requirements/selector.txt) (install PyTorch for your CUDA version first; the paper used CUDA 12.8) |
| runtime (Python 3.10) | asset construction: source-preserving import, adaptation, CoACD decomposition, USD export; the external-method gate | [`requirements/runtime.txt`](requirements/runtime.txt) |
| Isaac Sim 5.1 (Python 3.11) | physics services: construction check and final validation in two independent processes | [`requirements/isaac.txt`](requirements/isaac.txt) |
| analysis (any recent Python 3) | table and figure generators | [`requirements/analysis.txt`](requirements/analysis.txt) |

```bash
pip install -r requirements/selector.txt                                                  # selector environment
pip install -r requirements/runtime.txt                                                   # runtime environment
pip install 'isaacsim[all,extscache]==5.1.0' --extra-index-url https://pypi.nvidia.com   # Isaac Sim environment
pip install -r requirements/isaac.txt --extra-index-url https://pypi.nvidia.com
```

`scripts/run_pipeline.py` starts the physics services and the construction subprocesses itself. It only needs the interpreters and the locations of assets, checkpoints and outputs, all read from environment variables (`affordcraft/paths.py`):

```bash
export AFFORDCRAFT_ISAAC_PYTHON=/path/to/isaac-sim-5.1/python       # physics services
export AFFORDCRAFT_RUNTIME_PYTHON=/path/to/runtime-env/bin/python    # asset construction
export AFFORDCRAFT_PROJECT_ROOT=/path/to/workspace                   # asset sources, catalog/catalog.json, models/
export AFFORDCRAFT_RUNS=runs                                         # outputs
```

- **Models.** [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) (grounding, selection, object detection) and a DINOv2 image tower with its image processor (retrieval), under `$AFFORDCRAFT_PROJECT_ROOT/models/` ([docs/setup.md](docs/setup.md#models)).
- **Data.** The repository lists the inputs by public Open Images and COCO ids and the 11,372 library entries by their source ids. `scripts/prepare_inputs.py` builds hash-checked manifests from local image copies; the library catalog is built from local copies of PartNet-Mobility, Objaverse, Google Scanned Objects and YCB ([docs/data.md](docs/data.md)).

## ⚡ Quick Start

**1. CPU checks** (no GPU, no Isaac Sim), in the runtime environment:

```bash
python -m unittest discover -s tests    # 140 tests: contracts, geometry, decomposition cascade, detection rules, recovery, study variants, cached timeouts, selection checks, task verification
python -m pytest realrobot/tests        # conversion of the real-robot experiments, on synthetic data (needs numpy and pytest; pytest is in none of the requirements files)
```

Some of the unit tests use the Unix-only `fork` start method and `resource` module, so run them on Linux.

**2. Rebuild the paper's tables and figures** from the recorded results in [`analysis/results/`](analysis/results/). The table generators need only the standard library; the figures need `requirements/analysis.txt`. Outputs go to `analysis/out/`.

```bash
python analysis/tables/tables_main.py          # main comparison (Table 1) and the resource table
python analysis/tables/tables_ablation.py      # one-factor study with exact McNemar tests
python analysis/tables/tables_task_ready.py    # task readiness of every method
python analysis/figures/fig_time_to_pass.py    # accepted assets against the time budget per input
python analysis/stats.py                       # self-check of the statistics against recorded values
```

**3. Full pipeline** (GPU, Isaac Sim 5.1, models and library in place; `$SELECTOR` is the selector interpreter):

```bash
$SELECTOR scripts/build_visual_index.py --output runs/index/dinov2 --gpu 0
python scripts/prepare_inputs.py single --open-images /datasets/openimages_v7 --output runs/inputs/single_inputs.json
python scripts/prepare_inputs.py subset --single runs/inputs/single_inputs.json --output runs/inputs/subset_200.json
$SELECTOR scripts/run_pipeline.py --calibration --limit 3 --inputs runs/inputs/subset_200.json \
    --index runs/index/dinov2 --output runs/calibration/pipeline --gpu 0
```

Formal runs first check the physics services on seven known positive and negative controls, freeze the experiment definition (`scripts/freeze_experiment.py`), run in shards, and are merged and scored by `scripts/merge_shards.py` and `scripts/export_final_results.py`. [docs/running.md](docs/running.md) gives the exact commands for the single-object experiment (including the configuration of Table 1), the one-factor study, the selection study and the cluttered images.

## 📚 Documentation

| Document | Description |
| :-- | :-- |
| [Setup](docs/setup.md) | The three environments, environment variables, model checkpoints and CPU checks |
| [Data](docs/data.md) | Input manifests (Open Images, COCO), the library index and catalog schema, the nested libraries of the scaling study |
| [Running](docs/running.md) | Commands for the method's runs: visual index, inputs, calibration and freezing, single-object run (with the configuration of Table 1), one-factor study, selection study, cluttered images; pointers to the external methods, timing and the other studies |
| [Provenance](docs/provenance.md) | How the published code relates to the frozen code of the paper's runs, with the sha256 of every original file |
| [Scripts](scripts/README.md) | Entry points of the method and the interpreter each one needs |
| [Evaluation](evaluation/README.md) | The common physical gate for external outputs (native and adapted), aggregation, evaluation with the native up axis, clean-GPU timing, API cost, task readiness |
| [Physical gate for external outputs](evaluation/gate/README.md) | Scoring one external method's outputs with the frozen gate; the native-manifest contract |
| [Task readiness: human annotation](evaluation/task_readiness/annotation/README.md) | Scoring of the human annotation; the items, the images shown to the annotators and the labels are in [`analysis/results/task_readiness/`](analysis/results/task_readiness/README.md) |
| [Task readiness: actuation test](evaluation/task_readiness/actuation/README.md) | Tests in simulation whether the movable parts of every accepted asset move and can be opened and closed by an arm |
| [Baselines](baselines/README.md) | Run wrappers, exporters and compatibility changes for the seven external image-to-asset methods |
| [Policy learning](policy/README.md) | Single-asset and composed-scene manipulation studies with action heads on frozen OpenVLA-OFT features; studies on unseen library assets, held-out objects and stronger learners |
| [Structure study](scripts/structure_study/README.md) | Structure of the selector's first choice on held-out objects |
| [Real-robot conversion](realrobot/README.md) | From a delivered asset to the numbers a robot program needs to open a door or drawer or to pick the object up; the scaling rule |
| [Analysis](analysis/README.md) | Generators of Tables 1 to 19 and the data figures, and the recorded results they read; the other appendix tables come from the summarizers of their studies |

In these documents and in the code of `evaluation/` and `analysis/`, *the submission* and *submitted* refer to the first version of the paper ([arXiv:2610.06643v1](https://arxiv.org/abs/2610.06643v1)) and its results, and *the revised manuscript* to the current version.

## 🗂️ Repository Structure

```text
AffordCraft/
├── affordcraft/       # method package: grounding and selection, retrieval index, adaptation, physical gate
├── scripts/           # entry points: visual index, inputs, calibration, pipeline runs, shard merging, scoring;
│                      # structure_study/ (structure of the first choice on held-out objects)
├── tests/             # CPU unit tests of the method
├── data/
│   ├── inputs/        # 2,000 single-object inputs, 200-input subset, 50 cluttered COCO images (public ids)
│   └── library/       # library_index.csv: the 11,372 library entries
├── evaluation/        # physical gate for external outputs, aggregation, up-axis re-evaluation, clean-GPU timing,
│                      # API cost; task readiness (human annotation, actuation test)
├── baselines/         # run wrappers and exporters of the seven external image-to-asset methods
├── policy/            # single-asset and composed-scene manipulation studies; unseen library assets,
│                      # held-out objects, stronger learners
├── realrobot/         # conversion of a delivered asset into the numbers of the real-robot tasks, scaling rule
├── analysis/          # table and figure generators, recorded result summaries (results/), and the human
│                      # annotation of task readiness (results/task_readiness/): items, images, labels
├── docs/              # setup, data, running, provenance
├── requirements/      # pinned requirements of each environment
└── assets/            # images used by this README
```

## 📊 Results

Single-photograph construction from the full image (Table 1 of the paper). The export and gate columns are percentages of the *N* inputs. *Native*: passes the physical gate as delivered; *Adapted*: passes after our common physical adaptation; *Artic.*: accepted with a movable joint. *Corr.*, *Ready*: share of the 200 labeled inputs with a task-correct and a task-ready asset. The time and cost columns come from 200 timed inputs per method, every timed input counted: median and mean time per input, pass within five minutes, median GPU minutes per accepted and per task-ready asset (an estimate), and total GPU minutes per accepted asset over all timed inputs.

| Method | *N* | Export | Native | Adapted | Artic. | Corr. | Ready | Median time (s) | Mean time (s) | Pass in 5 min (%) | GPU min per pass | GPU min per ready | GPU min per pass, total |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| ***Generative reconstruction or mesh generation from one RGB image*** | | | | | | | | | | | | | |
| PhysX-Anything | 2,000 | 97.85 | 46.55 | 31.45 | 17.25 | 7.50 | 6.50 | 525.2 | 601.8 | 12.5 | 18.8 | 167.8 | 19.5 |
| PhysX-Omni | 2,000 | 98.05 | 36.50 | 26.65 | 16.35 | 11.50 | 10.00 | 489.6 | 545.5 | 13.0 | 22.4 | 102.8 | 25.3 |
| PAct | 2,000 | 94.60 | 26.40 | 17.60 | 16.20 | 2.50 | 2.51 | 79.7 | **90.2** | 28.0 | 5.0 | 61.4 | 5.4 |
| PartCrafter | 2,000 | **99.95** | – | 6.10¶ | 0.00 | 3.00 | 3.00 | 304.4‡ | 345.7‡ | 6.5‡ | 83.2‡ | 194.1‡ | 76.8‡ |
| TRELLIS.2 | 2,000 | 98.80 | – | 27.55 | 0.00 | 9.00 | 9.00 | 447.8‡ | 541.9‡ | 3.5‡ | 27.1‡ | 88.8‡ | 30.6‡ |
| ***Library retrieval or general agent*** | | | | | | | | | | | | | |
| Articulate-Anything | 200 | 81.00 | – | **35.00** | 35.00 | 28.00 | 16.50 | 409.9‡§ | 477.9‡§ | 16.0‡§ | 19.5‡§ | 41.4‡§ | 22.8‡§ |
| GPT-6 Astra agent | 200 | 99.50 | 34.50 | 22.00 | 27.00 | 31.50 | 27.50 | 1423.0§ | 1935.0§ | 6.0§ | 68.7§ | 101.2§ | 93.5§ |
| **AffordCraft (ours)** | 2,000 | 85.65 | **85.65** | – | **56.25** | **62.50** | **53.50** | **44.1** | 175.5 | **71.5** | **0.86** | **1.3** | **3.5** |

<sub>‡ adapted path; § own API run; ¶ separate free bodies (one rigid body: 25.45%); – not applicable. The two API-based routes run on a registered 200-input subset that keeps every category. `python analysis/tables/tables_main.py` regenerates this table from `analysis/results/`.</sub>

## 📝 Citation

If you find AffordCraft useful, please cite:

```bibtex
@misc{yang2026affordcraft,
  title         = {{AffordCraft}: Scalable Construction of Task-Ready Simulation Assets from Single Images},
  author        = {Yang, Haoyun and Zhou, Xueyang and Xie, Ziyi and Chen, Yongchao},
  year          = {2026},
  eprint        = {2610.06643},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2610.06643}
}
```

## 🙏 Acknowledgements

The asset library draws on [PartNet-Mobility](https://arxiv.org/abs/2003.08515) (SAPIEN), [Objaverse](https://objaverse.allenai.org/) (objects released under CC BY), [Google Scanned Objects](https://arxiv.org/abs/2204.11918) and the [YCB object set](https://arxiv.org/abs/1502.03143); the input photographs come from [Open Images](https://storage.googleapis.com/openimages/web/index.html) and [COCO](https://cocodataset.org/). The pipeline uses [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) for grounding, selection and object detection, [DINOv2](https://github.com/facebookresearch/dinov2) for retrieval ([CLIP](https://github.com/openai/CLIP) in the encoder-replacement study), [CoACD](https://github.com/SarahWeiii/CoACD) for convex decomposition, [OpenUSD](https://openusd.org/) for export, and [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac/sim) for the physical gate and the manipulation studies, whose action heads build on frozen [OpenVLA-OFT](https://github.com/moojink/openvla-oft) features. We thank the authors of PhysX-Anything, PhysX-Omni, PAct, PartCrafter, TRELLIS.2, Articulate-Anything and GPT6-real2sim for releasing the code we compare against ([baselines/](baselines/README.md)).

For questions, please open an issue or email the corresponding author, [Yongchao Chen](mailto:chenyongchao@mail.tsinghua.edu.cn).

## ⚖️ License

The code in this repository is released under the [MIT License](LICENSE). The input manifests and the library index only reference third-party collections (Open Images, COCO, PartNet-Mobility, Objaverse, Google Scanned Objects, YCB), which remain under their own licenses and terms. The human annotation is the exception: the 200 photographs shown to the annotators, in [`analysis/results/task_readiness/media/photos/`](analysis/results/task_readiness/media/photos/), are Open Images works under CC BY 2.0, with license and source page in [`PHOTO_ATTRIBUTION.csv`](analysis/results/task_readiness/PHOTO_ATTRIBUTION.csv); the renderings and motion animations next to them show the evaluated assets. The external methods that the wrappers in [`baselines/`](baselines/) run are referenced, not copied, and keep their original licenses. `policy/stronger_learners/isaaclab_port/push/isaaclab.python.headless.physics.kit.in` is a variant of an [Isaac Lab](https://github.com/isaac-sim/IsaacLab) app file and stays under the Isaac Lab framework's BSD-3-Clause license.
