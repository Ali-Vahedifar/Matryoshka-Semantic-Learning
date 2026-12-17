"""The cell of the paper's 5G section.

    python -m fiveg.paper_cell | tee results/fiveg/cell.log
"""

from fiveg import cell
from fiveg import cell_bandwidth as cb
from fiveg.cell import fronts
from fiveg.paper_5g import IMGR_TARGET, runs
from fiveg.tables import load
from fiveg.target import fair


def options(task, target, mcs):
    FM, _ = fronts(load(runs(task)[0]), mcs, cb.CHANNEL)
    FU, _ = fronts(load(runs(task)[1]), mcs, cb.CHANNEL)
    return {"MSL": FM, "U-DeepSC": FU}, target


def main():
    cell.POWER_ON_PRBS = False
    cb.CHANNEL = "rayleigh-item"
    cb.DIR = "cell_paper"
    cb.options = options
    cb.TASKS = [(t, IMGR_TARGET if t == "imgr" else fair(f"udeepsc_unified_{t}", 0.9)[0], lab)
                for t, _, lab in cb.TASKS]
    print("targets:", {t: x for t, x, _ in cb.TASKS}, flush=True)
    cb.main()


if __name__ == "__main__":
    main()
