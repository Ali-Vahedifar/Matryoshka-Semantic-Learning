"""Train all models of the benchmark, a few at a time.

    python -m experiments.train_all --list
    python -m experiments.train_all --max-concurrent 3
    python -m experiments.train_all --seeds
"""

import argparse
import glob
import json
import os
import subprocess
import time

PY = "python"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = dict(os.environ, PYTHONPATH=ROOT)

TASKS = ("textc", "msa", "imgc", "textr", "imgr", "vqa")

SEEDS_PER_TASK = {"textc": 10, "msa": 10, "imgc": 10,
                  "textr": 3, "imgr": 3, "vqa": 3}

# test items used in the SSCC sweep
SSCC_LIMIT = {"textc": 872, "textr": 872, "msa": 100000,
              "imgc": 10000, "imgr": 10000, "vqa": 8000}


def task_of(name):
    """Job name -> which of the six tasks it measures"""
    for t in sorted(TASKS, key=len, reverse=True):
        if name.endswith(t):
            return t
    raise AssertionError(f"no task in job name: {name}")

JOBS = [
    ("msl_imgc",  "runs/msl/msl_imgc",
     [PY, "-m", "MSL.train_msl", "--tasks", "imgc", "--epochs", "200",
      "--out", "./runs/msl", "--tag", "msl_imgc"]),
    ("msl_imgr",  "runs/msl/msl_imgr",
     [PY, "-m", "MSL.train_msl", "--tasks", "imgr", "--epochs", "200",
      "--out", "./runs/msl", "--tag", "msl_imgr"]),
    ("msl_vqa",   "runs/msl/msl_vqa",
     [PY, "-m", "MSL.train_msl", "--tasks", "vqa", "--epochs", "12",
      "--eval-every", "2", "--batch-size", "128", "--eval-batches", "160",
      "--out", "./runs/msl", "--tag", "msl_vqa"]),
    ("msl_textr", "runs/msl/msl_textr",
     [PY, "-m", "MSL.train_msl", "--tasks", "textr", "--epochs", "30",
      "--eval-every", "3", "--out", "./runs/msl", "--tag", "msl_textr"]),
    ("msl_textc", "runs/msl/msl_textc",
     [PY, "-m", "MSL.train_msl", "--tasks", "textc", "--epochs", "60",
      "--eval-every", "5", "--out", "./runs/msl", "--tag", "msl_textc"]),
    ("msl_msa",   "runs/msl/msl_msa",
     [PY, "-m", "MSL.train_msl", "--tasks", "msa", "--epochs", "100",
      "--eval-every", "5", "--batch-size", "64",
      "--out", "./runs/msl", "--tag", "msl_msa"]),

    ("udeepsc_imgr", "runs/udeepsc/udeepsc_imgr",
     [PY, "-m", "baselines.udeepsc.train", "--task", "imgr", "--epochs", "200"]),
    ("udeepsc_imgc", "runs/udeepsc/udeepsc_imgc",
     [PY, "-m", "baselines.udeepsc.train", "--task", "imgc", "--epochs", "200"]),
    ("udeepsc_vqa",  "runs/udeepsc/udeepsc_vqa",
     [PY, "-m", "baselines.udeepsc.train", "--task", "vqa", "--epochs", "12",
      "--eval-every", "2", "--batch-size", "128", "--eval-batches", "160"]),
    ("udeepsc_textr", "runs/udeepsc/udeepsc_textr",
     [PY, "-m", "baselines.udeepsc.train", "--task", "textr", "--epochs", "30",
      "--eval-every", "3"]),
    ("udeepsc_textc", "runs/udeepsc/udeepsc_textc",
     [PY, "-m", "baselines.udeepsc.train", "--task", "textc", "--epochs", "60",
      "--eval-every", "5"]),
    ("udeepsc_msa",  "runs/udeepsc/udeepsc_msa",
     [PY, "-m", "baselines.udeepsc.train", "--task", "msa", "--epochs", "100",
      "--eval-every", "5", "--batch-size", "64"]),

    ("deepsc_textr", "runs/deepsc/deepsc_textr",
     [PY, "-m", "baselines.deepsc.train", "--epochs", "30", "--eval-every", "3"]),
    ("musc_vqa", "runs/musc/musc_vqa",
     [PY, "-m", "baselines.musc.train", "--epochs", "12", "--eval-every", "2",
      "--batch-size", "128"]),
    ("vqvae_imgr", "runs/vqvae/vqvae_imgr",
     [PY, "-m", "baselines.vqvae.train", "--task", "imgr",
      "--link", "coded", "--epochs", "200"]),
    # only initialises vqvae_imgc
    ("vqvae_uncoded_imgr", "runs/vqvae/vqvae_imgr_uncoded",
     [PY, "-m", "baselines.vqvae.train", "--task", "imgr",
      "--link", "uncoded", "--epochs", "200", "--tag", "vqvae_imgr_uncoded"]),
    ("vqvae_imgc", "runs/vqvae/vqvae_imgc",
     [PY, "-m", "baselines.vqvae.train", "--task", "imgc",
      "--link", "coded", "--epochs", "200",
      "--init", "runs/vqvae/vqvae_imgr_uncoded/best.pt"]),

    ("sscc_clean_imgc", "runs/sscc_receiver/clean_imgc",
     [PY, "-m", "baselines.sscc.train_receiver", "--task", "imgc", "--epochs", "200"]),
    ("sscc_clean_imgr", "runs/sscc_receiver/clean_imgr",
     [PY, "-m", "baselines.sscc.train_receiver", "--task", "imgr", "--epochs", "200"]),
    ("sscc_clean_textc", "runs/sscc_receiver/clean_textc",
     [PY, "-m", "baselines.sscc.train_receiver", "--task", "textc", "--epochs", "60",
      "--eval-every", "5"]),
    ("sscc_clean_msa", "runs/sscc_receiver/clean_msa",
     [PY, "-m", "baselines.sscc.train_receiver", "--task", "msa", "--epochs", "100",
      "--eval-every", "5", "--batch-size", "64"]),
    ("sscc_clean_vqa", "runs/sscc_receiver/clean_vqa",
     [PY, "-m", "baselines.sscc.train_receiver", "--task", "vqa", "--epochs", "12",
      "--eval-every", "2", "--batch-size", "128", "--eval-batches", "160"]),
]


def seed_jobs(jobs, seeds_per_task):
    """Expand each baseline job into its extra seeds (1..n-1)"""
    out = []
    for name, run_dir, cmd in jobs:
        if name.startswith("msl_") or name == "vqvae_uncoded_imgr":
            continue
        for seed in range(1, seeds_per_task.get(task_of(name), 1)):
            base, tag = os.path.split(run_dir)
            new_tag = f"{tag}_s{seed}"
            new_dir = os.path.join(base, new_tag)
            extra = ["--out", "./" + base, "--tag", new_tag, "--seed", str(seed)]
            if name.startswith("sscc_clean_"):
                task = task_of(name)
                out.append((f"{name}_s{seed}", new_dir, ["bash", "-c",
                    " && ".join([
                        " ".join(cmd + extra),
                        f"{PY} -m baselines.sscc.evaluate --task {task} "
                        f"--ckpt {new_dir}/best.pt --limit {SSCC_LIMIT[task]} "
                        f"--out ./runs/sscc_s{seed}",
                        f"rm -f {new_dir}/*.pt"])]))
            else:
                out.append((f"{name}_s{seed}", new_dir, cmd + extra))
    return out


def drop_checkpoints(run_dir):
    """The tables read only JSON"""
    for f in glob.glob(os.path.join(run_dir, "*.pt")):
        os.remove(f)


def is_done(run_dir):
    path = os.path.join(run_dir, "metrics.json")
    if not os.path.exists(path):
        return False
    try:
        with open(path) as f:
            m = json.load(f)
    except json.JSONDecodeError:
        return False
    return m.get("epochs_completed", 0) >= m.get("epochs_target", 1)


def waits_for(cmd):
    """The checkpoint a job starts from (--init), if it is not there yet"""
    init = cmd[cmd.index("--init") + 1] if "--init" in cmd else None
    return init if init and not os.path.exists(init) else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-concurrent", type=int, default=3)
    p.add_argument("--list", action="store_true")
    p.add_argument("--only", default=None, help="comma-separated job names")
    p.add_argument("--poll", type=int, default=30)
    p.add_argument("--seeds", action="store_true",
                   help="queue the baselines' seeds 1..n-1 (SEEDS_PER_TASK) "
                        "instead of the seed-0 runs")
    p.add_argument("--drop-checkpoints", action="store_true",
                   help="delete *.pt when a job finishes (implied by --seeds)")
    args = p.parse_args()

    jobs = seed_jobs(JOBS, SEEDS_PER_TASK) if args.seeds else JOBS
    if args.only:
        want = set(args.only.split(","))
        jobs = [j for j in jobs if j[0] in want]

    if args.list:
        for name, run_dir, cmd in jobs:
            print(f"{'DONE' if is_done(run_dir) else '    '}  {name:20s} {run_dir}")
        return

    os.makedirs("logs", exist_ok=True)
    pending = [j for j in jobs if not is_done(j[1])]
    skipped = [j[0] for j in jobs if is_done(j[1])]
    if skipped:
        print(f"already finished, skipping: {', '.join(skipped)}", flush=True)

    running = []  # (name, Popen, log handle, start)
    while pending or running:
        while len(running) < args.max_concurrent:
            i = next((i for i, j in enumerate(pending) if not waits_for(j[2])), None)
            if i is None:
                break
            name, run_dir, cmd = pending.pop(i)
            log = open(f"logs/{name}.log", "a")
            log.write(f"\n===== launched {time.strftime('%F %T')} =====\n")
            log.flush()
            proc = subprocess.Popen(cmd, cwd=ROOT, env=ENV,
                                    stdout=log, stderr=subprocess.STDOUT)
            running.append((name, proc, log, time.time()))
            print(f"[{time.strftime('%T')}] start {name} (pid {proc.pid})",
                  flush=True)

        if not running:
            print("not started: " + ", ".join(f"{j[0]} (needs {waits_for(j[2])})" for j in pending), flush=True)
            break
        time.sleep(args.poll)

        still = []
        for name, proc, log, t0 in running:
            rc = proc.poll()
            if rc is None:
                still.append((name, proc, log, t0))
            else:
                log.close()
                mins = (time.time() - t0) / 60
                status = "ok" if rc == 0 else f"FAILED rc={rc}"
                if rc == 0 and (args.seeds or args.drop_checkpoints):
                    drop_checkpoints(dict(
                        (j[0], j[1]) for j in jobs).get(name, ""))
                print(f"[{time.strftime('%T')}] done  {name}  {status}  "
                      f"({mins:.1f} min)", flush=True)
        running = still

    print("queue empty", flush=True)


if __name__ == "__main__":
    main()
