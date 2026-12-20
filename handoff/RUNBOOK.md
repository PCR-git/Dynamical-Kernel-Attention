# Runbook: running experiments for the DKA paper

This file is written for the person, or the coding agent, who runs experiments for us on their own GPUs. Follow it
step by step. Every experiment is already defined in the code; your job is to set up the environment, prove that your
machine reproduces our numbers, run the lists we give you, and send the results back. **You never change code,
hyperparameters or run lists.**

## Rules

1. **Do not modify anything** in the repository except the `runs/` and `results/` folders: no code, presets, lists or
   tests, even to "fix" an error. If something fails, stop that part and report it (see "When something goes wrong").
2. **Use the exact commit we name** (step 0). We tag each stage; new work comes with a new tag.
3. **One run per GPU, and nothing else on that GPU.** Other jobs on the same GPU change timings and can cause
   out-of-memory errors.
4. **Do not skip steps 3 and 4.** If a test fails or the reproduction check fails, do not start the run lists.
5. **Keep everything in `runs/`** (including the `.pt` checkpoints) until we say it can be deleted. Only the small
   files go back through git (step 6).

## Step 0. Get the code

```bash
git clone https://github.com/PCR-git/Dynamical-Kernel-Attention.git
cd Dynamical-Kernel-Attention
git checkout handoff-stage1          # the tag for this stage; do not run from another commit
```

## Step 1. Environment

Linux is simplest (on Windows, use WSL2; native Windows needs `triton-windows` and Smart App Control switched off,
which blocks Triton's compiled files). A recent NVIDIA GPU (Ampere or newer) with a current driver.

```bash
conda create -n dka python=3.11 -y && conda activate dka
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # Linux wheels include Triton
pip install numpy tqdm matplotlib transformers datasets scikit-learn scipy
python -c "import torch, triton; print(torch.__version__, torch.version.cuda, triton.__version__, torch.cuda.is_available())"
nvidia-smi
```

Record the output of the last two commands; it goes into your first report.

Stage 1 needs **no datasets**: its tasks are generated on the fly.

## Step 2. Choose the GPUs

List the GPUs nobody else is using (`nvidia-smi`: no processes, near-zero memory). Use only those. Below, `0 1 2`
stands for your GPU indices.

## Step 3. Tests (about 15 minutes)

All must end with `0 failing test(s)`:

```bash
CUDA_VISIBLE_DEVICES=0 python tests/test_fused_rel.py        # the fused GPU kernels
CUDA_VISIBLE_DEVICES=0 python tests/test_exact_fused.py
python tests/test_tracking.py
python tests/test_state_tasks.py
python tests/test_sb_ladder.py
```

## Step 4. Reproduction check (about 1-3 hours)

Run our two reference S2 models and compare with our results:

```bash
bash handoff/launch.sh handoff/lists/repro.txt 0 1     # two GPUs (one is fine too: bash handoff/launch.sh ... 0)
tail -f runs/queue.log                                 # wait until "queue empty"
python handoff/check_reproduction.py
```

It must print `REPRODUCTION OK`. If it prints `REPRODUCTION FAILED`, stop and report (with the whole output).

## Step 5. Run stage 1

```bash
bash handoff/launch.sh handoff/lists/stage1.txt 0 1 2   # all your free GPUs
tail -f runs/queue.log
```

The workers take runs from `runs/queue_stage1.txt` in priority order (Tier 1 first) and keep going until it is empty;
they survive closing the terminal. Runs that fail are listed in `runs/queue_stage1.txt.failed` and the workers move
on. If the machine reboots, run the same launch command again: it resumes from the remaining queue (a run that was
interrupted is not restarted automatically; list it in your report).

Stage 1 has 97 runs. Rough times on one RTX 5080: S1/S3/S2 runs 10 minutes to 1.5 hours each (the explicit-kernel
variants are the slow ones), S4 and A5 runs 10-40 minutes each; about 60-80 GPU-hours in all.

## Step 6. Send the results back

At least once a day, and when the queue is empty:

```bash
bash handoff/collect_results.sh <your-name>       # copies metrics, results and logs (no checkpoints) to results/<your-name>/
git checkout -b results/<your-name>               # the first time; afterwards: git checkout results/<your-name>
git add results/<your-name>
git commit -m "results: <short description>"
git push -u origin results/<your-name>
```

Pushing needs write access to the repository (ask Peter to add you as a collaborator). Without it, zip
`results/<your-name>` and send it.

## When something goes wrong

Do not change anything to make it work. Send:

- the command you ran and its full output (or the run's log, `runs/logs/<preset>.log`);
- `runs/queue.log`, and `runs/queue_*.failed` if it exists;
- the output of step 1's two commands.

Then continue with the other runs if the failure is limited to one run; stop everything if a test or the
reproduction check failed.

## What the files are

| File | What it does |
|---|---|
| `handoff/lists/*.txt` | Run lists, one run per line: `<preset> <dataset>`, highest priority first |
| `handoff/launch.sh` | Starts one worker per GPU on a working copy of a list |
| `handoff/run_list.sh` | One worker: runs the lines of a queue one at a time on one GPU |
| `handoff/check_reproduction.py` | Compares your S2 reference runs with ours |
| `handoff/collect_results.sh` | Gathers the small result files for git |
| `handoff/reference/` | Our results for the reproduction check |

Each run calls `python train_lm.py --dataset <dataset> --preset <preset> --compile --name <preset> --out-dir runs`;
everything about a run (model, task, steps, seeds, evaluation) is in its preset (`dka/training/presets.py`).
