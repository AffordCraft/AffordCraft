# Stronger learners

Code of the paragraph "Stronger learners" in Appendix "Additional policy studies" and of its Tables `ppo` and `lora`:
learners stronger than the paper's frozen-backbone head, trained on the paper's tasks and data and judged with the
paper's success rules.

| Folder | Learner and setting | Numbers produced by this code |
|---|---|---|
| `isaaclab_port/door_drawer/` | PPO on the five door- and drawer-closing tasks of Table `vla-assets` in an Isaac Lab port of the single-asset tasks; the policy reads the simulator state | Table `ppo`: PPO 279/300 (93/100 per seed); baseline (the head's recorded episodes replayed in the port) 57/100, 56/100 in the paper's runner; paired by initial state 171 both, 108 only PPO, 0 only replay, 21 neither; the port agrees with the paper's runner on 142 of 195 replayed episodes |
| `isaaclab_port/push/` | PPO on the five push tasks: actor and critic first fitted to 100 successful episodes per task of a scripted pusher with the teacher's waypoints, reward at the teacher's contact height, fatal penetration relaxed to 15 mm during training only | 155/300 (camera 57/60, clock 56/60, display 40/60, bottle 2/60, box 0/60); 38/300 without the warm start and the contact-height target; replay 46/100 (58/100 in the paper's runner); by initial state (success in at least two of three seeds) 19 only PPO, 11 only replay |
| `lora/` | LoRA fine-tuning of the OpenVLA-OFT backbone (rank 32 on all linear layers, LIBERO-Spatial checkpoint, L1 action-chunk head) on the 664 round-2 scene episodes, 24,000 steps of batch 16 | Table `lora`: 2/100 (first sub-goal 38/100) against 11/100 (66/100) for the head on the same initial scenes; paired 1 only LoRA, 10 only head, 1 both, 88 neither; exact two-sided McNemar p = 0.012 |
| `visuomotor/` | visuomotor policy with trainable image encoders (one ResNet-18 per camera from ImageNet weights and a scene embedding, feeding the head's GRU, output layer and loss), 8,000 steps of 16 episodes, three seeds; then the same with 290 hand-over episodes added | Table `lora`: 24, 6, 0 of 100 (p against the head 0.015, 0.30, 0.001); solved by at least two of three seeds 2/100 (p = 0.022); with hand-over episodes 9, 0, 0 of 100 (p against the same seed without them 0.0041, 0.031, 1.0; against the head 0.79, 0.001, 0.001) |

## Contents

`isaaclab_port/door_drawer/`

| File | Role |
|---|---|
| `bake_tasks.py` | bakes the ten single-asset tasks into port inputs: `baked/<task>/object.usda`, `baked/<task>/task.json` (placement, held-out initial states, success parameters, the paper's result), `baked/franka.json` |
| `port_env.py` | vectorised Isaac Lab environment of the tasks with the success predicate, contact rules and fatal conditions of the paper's runner; observation = simulator state, action = joint-target increment |
| `train_ppo.py` | PPO training (rsl-rl), evaluation of a checkpoint on the 20 held-out initial states (`--eval_only`), replay of recorded joint targets (`--replay`) |
| `export_replay.py` | the head's recorded joint targets of one task, from the single-asset evaluation records |
| `run_isaaclab.sh` | runs a script with the Isaac Sim python and Isaac Lab on one GPU |
| `train_eval.sh` | training and final-checkpoint evaluation of a list of tasks for one seed |
| `replay.sh` | replay of the head's recorded episodes in the port |
| `summarize_ppo.py` | Table `ppo` |

`isaaclab_port/push/`

| File | Role |
|---|---|
| `port_env.py`, `train_ppo.py`, `export_replay.py`, `run_isaaclab.sh` | the door/drawer files with the push-task options, all off by default: push point at the teacher's contact height (`--push_rule teacher`), convex-hull bounds, resets from teacher states, warm start of actor and critic (`--bc`), penetration per contact category in the replay export, CPU-only runs (`NOGPU=1`) |
| `push_common.py` | push-task settings shared by `teacher.py` and `train_ppo.py` |
| `measure_geometry.py` | tool depth and wrist offset of the robot at the initial pose; convex-hull points of the object |
| `bake_settled.py` | settled start poses of the held-out episodes from the paper's runner records |
| `teacher.py` | scripted pusher with the teacher's waypoints; 100 successful episodes per task (`demos.pt`, `bank.pt`) |
| `run_push.sh` | stages `geometry`, `teacher`, `dev` (configurations E0-E3) and `heldout` |
| `summarize_push.py` | configuration choice on the dev starts and held-out read-out |
| `isaaclab.python.headless.physics.kit.in` | template of the physics-only Kit experience used with `NOGPU=1` |

`lora/`

| File | Role |
|---|---|
| `lora_common.py` | model construction on the paper's checkpoint loader (sha256-checked), OFT token layout, image transforms, action encoding |
| `train_lora.py` | LoRA fine-tuning |
| `serve_lora.py` | policy service with the scene runner's socket contract (one forward pass per query, no memory) |
| `evaluate.sh` | held-out evaluation with the unchanged `../scenes/scene_runner.py` (seed 2600, 10 episodes per scene, budget 1000) |
| `summarize_eval.py` | per-scene counts of an evaluation folder, as the scene study's `eval_summary` step |
| `compare_paired.py` | pairing with the head on the same 100 episodes, initial-scene check, McNemar test |
| `check_chain.py` | CPU check of the served model on training frames and on the queries the runner sent |

`visuomotor/`

| File | Role |
|---|---|
| `build_dataset.py` | image dataset of the 664 round-2 episodes (both views at 160x120, labels in the paper's encoding) |
| `visuomotor_policy.py` | V1 (the head's output layer and loss) and V2 (diffusion head) |
| `train.py` | training of one policy |
| `serve.py` | policy service with the scene runner's socket contract |
| `evaluate.py` | evaluation scheduler: policy services, runners of `../scenes/scene_runner.py`, reruns of infrastructure failures |
| `summarize_visuomotor.py` | dev choice and held-out read-out against the head and LoRA |
| `scene_runner_handover.py` | `../scenes/scene_runner.py` with `--mode handover` |
| `collect_handover.py` | collection scheduler of hand-over episodes |
| `build_handover.py` | dataset part of the hand-over episodes, with the inclusion rules |
| `merge_data.py` | the 664 episodes followed by the hand-over episodes; label start per episode |
| `train_handover.py` | `train.py` with the label start (no loss before the hand-over tick) |
| `summarize_handover_eval.py` | read-out with hand-over episodes against the head and against the same seed without them |
| `configs/*.json` | scheduler specifications of the runs |

## Environment

| Variable | Meaning |
|---|---|
| `AFFORDCRAFT_RUNS` | run root. Inputs: `exp3-complete-robot-tasks-v0-167/` (single-asset run, `../single_asset`) and `scenes_vla/` (scene study, `../scenes`); outputs: `stronger_learners/lora/`, `stronger_learners/visuomotor/` |
| `AFFORDCRAFT_ISAAC_PYTHON` | Isaac Sim 5.1.0 python (Isaac Lab port, scene runners) |
| `ISAACLAB_HOME` | Isaac Lab 2.3.2 checkout; its `source/` packages are put on `PYTHONPATH` |
| `AFFORDCRAFT_FRANKA_USD` | flattened Franka USD of the paper's runs (`bake_tasks.py`; `--franka` default of the scene runners) |
| `AFFORDCRAFT_SCENE_HANDLES` | optional override of `../scenes/data/handles_v1.json` |
| `OPENVLA_OFT_PYTHON` | python of the openvla-oft environment (LoRA, visuomotor policy, services, schedulers) |
| `OPENVLA_OFT_HOME`, `OPENVLA_OFT_CHECKPOINT`, `OPENVLA_OFT_CHECKPOINT_INVENTORY` | used through the scene study's round-2 `configuration.json` (`tools_dir`, base checkpoint, inventory); see `../scenes/README.md` |
| Isaac Lab scripts | `GPU`, `PGPU` (only this physical GPU visible), `DEV` (`cpu` = CPU PhysX), `EXP` (Kit experience), `NOGPU`, `KIT_EXTRA`; `train_eval.sh`: `IT`, `SEED`, `PAR`, `NE`, `OUT`, `TASKS`; `replay.sh`: `TASKS`, `VARIANT`, `OUT`; `run_push.sh`: `MAXJ` (parallel runs), `OMPT` (torch threads), `CFG` |
| `lora/evaluate.sh` | `GPU_SERVE`, `GPU_RUN`, `MANIFEST`, `OUT`, `EP`, `SEED`, `BUDGET` |

The Isaac Lab port writes its outputs next to its scripts (`baked/`, `runs_*/`, `settled/`, `geometry/`, `teacher/`,
summaries), as the executed runs did.

## Third-party code (not included)

- Isaac Sim 5.1.0, Isaac Lab 2.3.2, rsl-rl 3.1.2 (`rsl-rl-lib`). The paper's single-asset runner used Isaac Sim 6.0.1.
- openvla-oft at commit e4287e9 (https://github.com/moojink/openvla-oft) and the LIBERO-Spatial checkpoint;
  environment with torch 2.7.1+cu128, transformers 4.40.1, timm 0.9.10, peft 0.11.1.
- torchvision ResNet-18 ImageNet weights `resnet18-f37072fd.pth` (sha256
  `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`) in `visuomotor/weights/`, or `--weights`.
- `pxr` (usd-core) for `bake_tasks.py`, scipy for `measure_geometry.py`.

## Pipeline

### PPO, door and drawer tasks

```bash
cd isaaclab_port/door_drawer && mkdir -p logs
python3 bake_tasks.py --out baked                             # a python with pxr (usd-core); all ten single-asset tasks
export TASKS="articulated_03_storage_45638 articulated_02_storage_45526 articulated_01_microwave articulated_04_storage_46889 articulated_drawer_46236"
export KIT_EXTRA="--/plugins/carb.tasking.plugin/threadCount=8"
for s in 0 1 2; do GPU=0 IT=400 SEED=$s PAR=5 OUT=runs_ppo/seed$s ./train_eval.sh > logs/train_eval_seed$s.log 2>&1; done
GPU=0 ./replay.sh > logs/replay.log 2>&1                      # baseline: runs_replay/<task>/replay_compare_trained_vla.json
python3 summarize_ppo.py . runs_replay                        # Table ppo; runs_ppo/summary_ppo.json
```

PPO (rsl-rl): 512 environments x 32 steps per iteration, 400 iterations, actor and critic MLPs 256-256-128 (ELU),
clip 0.2, 5 epochs x 4 mini-batches, learning rate 3e-4 adapted to a KL target of 0.01, entropy coefficient 0.002;
the final checkpoint (`model_399.pt`) is evaluated on the 20 held-out initial states of each task. The three seeds
ran at the same time on one GPU. Run the replay on the same GPU model as the PPO evaluation; PhysX contact outcomes
can differ between GPU models. With all ten tasks in `TASKS`, `replay.sh` gives the agreement of the port with the
paper's runner (sum of `agreement` over `runs_replay/*/replay_compare_trained_vla.json`: 142 of 195 replayable
episodes).

### PPO, push tasks

```bash
cd isaaclab_port/push && mkdir -p logs
sed "s#@ISAACLAB_HOME@#$ISAACLAB_HOME#g" isaaclab.python.headless.physics.kit.in > isaaclab.python.headless.physics.kit
P="rigid_00_bottle rigid_compact_box_cf109672 rigid_compact_camera_9f360f3c rigid_compact_clock_ddb96318 rigid_compact_display_67ea5509"
python3 bake_settled.py settled $P                            # needs ../door_drawer/baked
for t in $P; do python3 export_replay.py $t trained_vla runs_replay/$t/paper_trained_vla.json; done
for st in geometry teacher dev; do bash run_push.sh $st > logs/run_push_$st.log 2>&1; done     # dev_summary.json
CFG=E2 bash run_push.sh heldout > logs/run_push_heldout.log 2>&1                                # heldout_summary.json
```

All push runs use CPU PhysX and CPU torch (`NOGPU=1`). Configurations: all use `--push_rule teacher --train_max_pen
0.015`; E0 nothing else, E1 half of the training resets from teacher states, E2 warm start of actor and critic from
the teacher episodes with initial noise 0.3, E3 = E2 + E1's resets. The dev stage trains each on seed 100 and
evaluates it on 20 training-range starts (seed 777); the configuration with the most successes is used for the
held-out stage (E2 in the paper's runs). Without the warm start and the contact-height target (38/300):

```bash
PHYS="--table paper --bounce 0.2 --ccd 1 --obj_tweak efei"
export NOGPU=1 OMP_NUM_THREADS=6 KIT_EXTRA="--/plugins/carb.tasking.plugin/threadCount=4"
for s in 0 1 2; do for t in $P; do o=runs_nowarm/seed$s/$t
  ./run_isaaclab.sh train_ppo.py --task_dir ../door_drawer/baked/$t --out $o --num_envs 512 --max_iterations 400 --seed $s $PHYS --train_max_pen 0.015
  ./run_isaaclab.sh train_ppo.py --task_dir ../door_drawer/baked/$t --out $o --eval_only $o/model_399.pt $PHYS --train_max_pen 0.015
done; done
for t in $P; do ./run_isaaclab.sh train_ppo.py --task_dir ../door_drawer/baked/$t --out runs_nowarm/replay/$t --replay runs_replay/$t/paper_trained_vla.json $PHYS; done
python3 summarize_push.py heldout runs_nowarm nowarm_summary.json
```

### LoRA fine-tuning

```bash
L=$AFFORDCRAFT_RUNS/stronger_learners/lora; cd lora
$OPENVLA_OFT_PYTHON train_lora.py --output $L/runs/lora_r32 --gpu 0 --steps 24000 --batch 8 --accum 2 --grad_ckpt 0 --num_workers 8
GPU_SERVE=0 GPU_RUN=0 ./evaluate.sh > $L/evaluate.log 2>&1     # $L/eval/lora_vla, $L/eval/eval_summary.json
python3 compare_paired.py $L/eval/lora_vla $AFFORDCRAFT_RUNS/scenes_vla/v20_vla/round2/eval/trained_vla   # $L/eval/paired_vs_paper.json
$OPENVLA_OFT_PYTHON check_chain.py --manifest $L/runs/lora_r32/checkpoint_manifest.json --eval $L/eval/lora_vla --output $L/check_chain
```

Inputs: the scene study's round 2 (`$AFFORDCRAFT_RUNS/scenes_vla/v20_vla/round2/`: `configuration.json`, `dataset/`,
and the head's held-out evaluation `eval/trained_vla`). Batch 16 = 8 x 2 accumulation steps, no gradient
checkpointing. The evaluation runs four runners in the paper's scene groups on one policy service; a crashed runner
resumes at its first unfinished episode (same seed), and re-running the script resumes.

### Visuomotor policy

```bash
V=$AFFORDCRAFT_RUNS/stronger_learners/visuomotor; cd visuomotor; PY=$OPENVLA_OFT_PYTHON
$PY build_dataset.py --out $V/data --procs 48
for k in V1 V2; do $PY train.py --data $V/data --kind $k --seed 100 --gpu 0 --steps 8000 --out $V/runs/dev_${k}_s100; done
$PY evaluate.py --spec configs/eval_dev.json
$PY summarize_visuomotor.py dev $V/eval_dev $V/dev_summary.json                 # choice: V1
for s in 0 1 2; do $PY train.py --data $V/data --kind V1 --seed $s --gpu 0 --steps 8000 --out $V/runs/V1_s$s; done
$PY evaluate.py --spec configs/eval_heldout.json
$PY summarize_visuomotor.py heldout $V/eval_heldout $V/heldout_summary.json
# hand-over episodes
$PY collect_handover.py --spec configs/collect_handover.json
$PY build_handover.py --runs $V/handover/collect --out $V/handover/data_handover --procs 48
$PY merge_data.py --base $V/data --base_images_sha256 $(sha256sum $V/data/images_u8_N2_120_160_3.bin | cut -d' ' -f1) \
    --part $V/handover/data_handover --out $V/handover/data_merged
for s in 100 0 1 2; do $PY train_handover.py --data $V/handover/data_merged --kind V1 --seed $s --gpu 0 --steps 8000 --out $V/runs/handover_V1_s$s; done
$PY evaluate.py --spec configs/eval_handover_dev.json
$PY evaluate.py --spec configs/eval_handover_heldout.json
$PY summarize_handover_eval.py dev $V/handover/eval_dev - $V/handover/dev_summary.json
$PY summarize_handover_eval.py heldout $V/handover/eval_heldout $V/eval_heldout $V/handover/heldout_summary.json
```

- Seeds of the initial scenes: dev 2800 (4 per scene), held-out 2600 (10 per scene, the head's held-out initial
  scenes), hand-over collection 3200 (30 per scene; not used for testing), dev with hand-over episodes 3000 (4 per
  scene). Episode i of a scene uses seed S*100000+i. Only the final checkpoint of each training is evaluated.
- Dev choice: most successes, then most first sub-goals, then V1.
- Hand-over episodes: the policy acts until a hand-over tick, then the scripted teacher finishes the episode. The tick
  is drawn per episode by the runner's `--handover-*` defaults (`run_handover` in `scene_runner_handover.py`): 0 to
  40 ticks after the first sub-goal, or (every other episode) when the gripper first comes within 2 to 15 cm of the
  object to be moved, with a fallback tick if it never does; at tick 300 if the first sub-goal is not reached. The
  dev policy and the three held-out policies take turns over the collection jobs. The paper's collection has 296
  episodes; `build_handover.py` keeps 290 (5 rejected by the dynamics filter, 1 with fewer than 8 labelled ticks).
- Schedulers: services and runners start on the cards of the specification's `gpus` (at most `max_per_gpu` runners
  per card, `services_per_policy` services per policy); `gpus`, `max_per_gpu` and `services_per_policy` decide only
  which card runs which episode. Re-running a scheduler with the same specification resumes it. Outputs per
  evaluation folder: `<policy>/<scene>__k<NN>/episode_XXXX/` (one folder per job of `job` episodes from index NN;
  `episode.json`, `trace.jsonl`, frames, `review.mp4`), the runner log of every attempt, `<policy>/service<k>/`,
  `runner.log`, `reruns.jsonl`, `held.jsonl`, `crashed/`, `completion.json`, and `ALERT` when the scheduler stopped
  on an error; the collection writes `skipped.jsonl` instead of `held.jsonl`.
- `train.py` writes `checkpoint_manifest.json` with the absolute path and sha256 of the final checkpoint; the services
  check the sha256 at load.

## Which code produced which result

- Table `ppo` and the 142/195 agreement: `isaaclab_port/door_drawer/`.
- Push tasks, 155/300 and the replay 46/100: `isaaclab_port/push/` with configuration E2. The 38/300 configuration
  ran with a copy of this code without the push-task options; those options are off by default here, and with the
  defaults the environment, training and evaluation are the same.
- `isaaclab_port/push/` also runs the door/drawer tasks; against `door_drawer/` it adds fields to the evaluation and
  replay records (penetration depth, settings). The door/drawer results come from `door_drawer/`.
- Table `lora`, LoRA columns: `lora/`.
- Table `lora`, trainable image encoders: `visuomotor/`. `evaluate.py` and `collect_handover.py` are the last
  versions of the two schedulers. The evaluations and the collection were run, and resumed, with successive versions
  of them; every version starts the identical runner command for every episode (and the collection versions use the
  same policy rotation), and the versions differ only in how infrastructure failures are rerun, held, skipped and
  recorded.

## Changes from the executed version

- Comments, docstrings and printed or logged text are in English; descriptions of machines and run history were
  removed.
- Paths: absolute paths became `AFFORDCRAFT_RUNS`, `AFFORDCRAFT_ISAAC_PYTHON`, `ISAACLAB_HOME`,
  `AFFORDCRAFT_FRANKA_USD` and `OPENVLA_OFT_PYTHON`, or paths relative to the script folders (`../../scenes` for the
  scene runner, scene specifications and evaluator; `../door_drawer/baked` for the push tasks). Paths in the scheduler
  specifications are expanded with `os.path.expandvars`. The visuomotor schedulers start their runners in the
  `../scenes` folder and `lora/evaluate.sh` in the calling folder, so `AFFORDCRAFT_FRANKA_USD` should be absolute.
  The Kit experience file is a template with an `@ISAACLAB_HOME@` placeholder.
- Names: files, modules, classes, functions and variables were renamed to the paper's terms. Output names that carried
  internal labels were renamed with unchanged values: the learner's keys in the paired tables of `compare_paired.py`
  and `summarize_visuomotor.py`, the policy prefix and the keys of the pairing with the policy without hand-over
  episodes in `summarize_handover_eval.py`, the default variant label of `serve.py`, the status file both services
  write at exit (`service_status.json`), the run folders and summary files of `summarize_push.py` and
  `summarize_ppo.py`, and the read-out mode `heldout`.
- Removed operational code: waits for free GPU memory (`nvidia-smi` polling, start margins), CUDA device pinning and
  waits on visible cards, a load-average pause, live control and parallelism files, release of episodes held by an
  earlier scheduler version, GPU-environment bookkeeping in the hand-over read-out, the smoke-test branch of
  `train_ppo.py`, the replay acceptance stage of the push job, and per-episode entries of the executed collection
  specification (skip list, runs marked as ended before the first action, cards to avoid, one allowed fourth run) that
  handled failures of particular cards. Cards are chosen by the fewest running runners (the executed schedulers broke
  ties by free memory). Not published: transfer and deployment scripts, run chains and monitors, smoke tests,
  diagnostics, earlier scheduler versions with their generators and tests, and the generator of
  `scene_runner_handover.py` (its output is published).
- The scheduler specifications of the runs are rewritten as `visuomotor/configs/*.json` with the executed seeds,
  episode counts, job sizes, budgets, hand-over options and policy order; `gpus`, `max_per_gpu` and
  `services_per_policy` are example values. The held-out evaluation without hand-over episodes ran from two
  specifications (seed 0; seeds 1 and 2) with the same seed and output folder; `eval_heldout.json` holds all three.
- Python files are formatted with black (line length 120); apart from the edits above, each file's syntax tree equals
  the executed file's.
- Not included: datasets, checkpoints, LoRA adapters, ResNet-18 weights, per-episode records, frames, videos, logs.
