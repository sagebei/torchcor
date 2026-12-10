"""What a beat run writes: pv.csv, the per-beat comparison and plots, surface frames."""

import json
import time

import pandas as pd
import torch

from torchcor.mechanics.mesh import boundary_faces
from torchcor.mechanics.visualisation import VtkSeries

from reference import cavity_trace
from study import CHAMBERS

FRAME = 10.0                                      # ms between ParaView frames
NAMES = dict(lv="Left ventricle", rv="Right ventricle", la="Left atrium", ra="Right atrium")


def plot_pv(ours, theirs, path, title):
    """Pressure-volume loops of the four chambers, ours against the reference."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, surface = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": grid, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted, "text.color": ink,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": surface, "axes.facecolor": surface})
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.5), constrained_layout=True)
    for ax, c in zip(axes.flat, CHAMBERS):
        ax.plot(theirs[c]["Volume"], theirs[c]["Pressure"], color="#eb6834", lw=2,
                solid_joinstyle="round", label="Reference")
        ax.plot(ours[f"V_{c}"], ours[f"p_{c}"], color="#2a78d6", lw=2, solid_joinstyle="round",
                label="TorchCor")
        ax.set_title(NAMES[c], loc="left", color=ink, fontsize=10)
        ax.set_xlabel("volume (mL)")
        ax.set_ylabel("pressure (mmHg)")
        ax.grid(color=grid, lw=0.6)
        ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False)
    fig.suptitle(f"{title}: pressure-volume loops", color=ink, fontsize=11, x=0.02, ha="left")
    fig.savefig(path, dpi=200)
    plt.close(fig)


class Recorder:
    """A pv.csv row per mechanics step; per-beat comparison; surface frames.

    ``after_mechanics`` and ``after_step`` are the runner's output hooks;
    ``after_step`` also switches on Land's stretch rate at
    ``inputs.clock.land_rate_on`` (see run_parameter_file.py).
    """

    def __init__(self, output, inputs, heart, cavity, pressures, circulation, driver, t0):
        self.output, self.inputs, self.heart, self.cavity = output, inputs, heart, cavity
        self.pressures, self.circulation, self.driver, self.t0 = pressures, circulation, driver, t0
        self.rows, self.cycle = [], inputs.clock.cycle
        self.reference = {c: cavity_trace(inputs.run, c) for c in CHAMBERS}
        self.reference_end = min(float(f.index.max()) for f in self.reference.values())
        surface = boundary_faces(heart.mesh)
        self.surface_nodes, self.surface_triangles = torch.unique(surface, return_inverse=True)
        self.series = VtkSeries(output / "vtk", "heart")
        self.due = {"frame": 0.0, "print": 0.0, "beat": self.cycle}

    def row(self, t, iterations, converged):
        p, v = self.pressures.p, self.pressures.volume
        vessels = self.circulation.pressures(p)
        flows = self.pressures.history[-1]["flows"] if self.pressures.history else {}
        self.rows.append({"t": t, **{f"p_{c}": x for c, x in zip(CHAMBERS, p)},
                          **{f"V_{c}": x for c, x in zip(CHAMBERS, v)},
                          **{f"p_{k}": vessels[k] for k in ("sat", "pat", "svn", "pvn")},
                          **{f"q_{k}": flows.get(k, 0.0) for k in ("ao", "mi", "po", "ti")},
                          "iterations": iterations, "converged": converged,
                          "volume_residual_ml": (self.pressures.history[-1]["residual"]
                                                 if self.pressures.history else 0.0),
                          "blood_ml": self.circulation.blood_volume(),
                          "wall": time.time() - self.t0})

    def beat(self, beat):
        """Our beat against the reference, printed and plotted, if the reference completed it."""
        lo, hi = (beat - 1) * self.cycle, beat * self.cycle
        if self.reference_end < hi - 1.0:
            print(f"\nbeat {beat}: the reference run ends at {self.reference_end:.0f} ms; "
                  "no complete reference beat", flush=True)
            return
        frame = pd.DataFrame(self.rows)
        ours = frame[(frame.t >= lo) & (frame.t < hi)]
        theirs = {c: f[(f.index >= lo) & (f.index < hi)] for c, f in self.reference.items()}
        print(f"\nbeat {beat}   EDV (mL)       ESV (mL)       peak p (mmHg)\n"
              "         ours   ref     ours   ref     ours   ref")
        for c in CHAMBERS:
            v, cv = ours[f"V_{c}"], theirs[c]["Volume"]
            print(f"  {c.upper()}   {v.max():6.1f} {cv.max():6.1f}   {v.min():6.1f} {cv.min():6.1f}"
                  f"   {ours[f'p_{c}'].max():6.1f} {theirs[c]['Pressure'].max():6.1f}", flush=True)
        plot_pv(ours, theirs, self.output / f"pv_loops_beat{beat}.png",
                f"HCM3 combination {self.inputs.case}, beat {beat}")

    def after_mechanics(self, t, iterations, converged):
        self.row(t, iterations, converged)
        if t >= self.due["beat"] - 1e-9:
            self.beat(int(round(self.due["beat"] / self.cycle)))
            self.due["beat"] += self.cycle
        if t >= self.due["print"] - 1e-9:
            last = self.rows[-1]
            print(f"t {t:7.1f} ms | p (mmHg) " +
                  " ".join(f"{c.upper()} {last[f'p_{c}']:5.1f}" for c in CHAMBERS) +
                  " | V (mL) " + " ".join(f"{c.upper()} {last[f'V_{c}']:5.1f}" for c in CHAMBERS) +
                  f" | aorta {last['p_sat']:5.1f} | {iterations} it"
                  f"{'' if converged else ' (NOT converged)'} | {time.time() - self.t0:6.0f} s",
                  flush=True)
            pd.DataFrame(self.rows).to_csv(self.output / "pv.csv", index=False)
            self.due["print"] += 10.0

    def after_step(self, t, vm, calcium):
        land = self.driver.model
        if not land.velocity and t >= self.inputs.clock.land_rate_on - 1e-9:
            land.velocity = True                  # from the next contraction step on
            print(f"t {t:.2f} ms: Land now uses the stretch rate (the Newton schedule)",
                  flush=True)
        if t >= self.due["frame"] - 1e-9:
            coupling, mesh, nodes = self.heart.coupling, self.heart.mesh, self.surface_nodes
            u = coupling.displacement.reshape(-1, 3)
            self.series.write(round(t, 6), 1000.0 * (mesh.points + u)[nodes], self.surface_triangles,
                              point_data=dict(vm=vm[nodes], tension=self.driver.tension[nodes],
                                              stretch=coupling.stretch()[0][nodes],
                                              displacement=1000.0 * u[nodes]))
            self.due["frame"] += FRAME

    def finish(self):
        pd.DataFrame(self.rows).to_csv(self.output / "pv.csv", index=False)
        (self.output / "timing.json").write_text(json.dumps({
            "total_wall_seconds": time.time() - self.t0,
            "mechanics_pressure_trials": {"calls": self.cavity.calls,
                                          "wall_seconds": self.cavity.wall_seconds},
            "completed_time_ms": self.rows[-1]["t"]}, indent=2) + "\n")
