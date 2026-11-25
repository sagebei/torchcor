"""Pre-pacing: bring an ionic model to its steady state at a heart rate before a simulation.

A cell model's published initial state is rarely steady at the rate and with the
parameters of a given simulation: ion concentrations and the calcium stored in
the sarcoplasmic reticulum take tens to hundreds of beats to settle, and until
they do the calcium transient, and the tension it drives, drift from beat to
beat.  :class:`PrePace` paces a single cell of the model until they settle and
writes that state into the model's ``state_values``, from which ``initialize``
starts every cell, so a tissue built with the model starts from it.

    from torchcor.electrophysiology import PrePace

    cell = ToRORdDynCl(dt=0.02, cell_type="ENDO", device="cpu")
    cell.Gncx_b = 1.5e-3                       # parameters first: they shape the steady state
    pacer = PrePace(cycle_length=833.0, beats=200)
    pacer(cell)                                # cell.state_values now hold the paced state
    pacer.save_state("cell.pt", cell)          # later: PrePace.load_state("cell.pt", cell)
    solver = ReactionEikonal([cell], ...)      # or Monodomain: starts from the paced state

The cell is stepped as the tissue solvers step it -- forward Euler on the
membrane voltage, ``V += dt * dV/dt``, with the model's own updates of the rest
-- and stimulated at the start of every cycle; the state is taken at the end of
the last cycle, just before the next stimulus.  The default stimulus, 60 mV/ms
(uA/uF) for 1 ms, is a common single-cell pacing stimulus; models with a
normalised voltage (Aliev-Panfilov, Mitchell-Schaeffer, ...) need their own.  A single cell
is paced fastest on the CPU, so it is always paced there, whatever device the
model was made for: the model (and contraction model) are moved to the CPU for
the pacing and back after it.  The paced ``state_values`` carry over to the
model's own device when it is next initialised (:meth:`load_state` likewise).

The ionic model runs in C: its own step is traced, translated to C and
compiled once (:class:`~torchcor.electrophysiology.translator.CellProgram`),
with the same updates in the same order, about a hundred times faster than
stepping it from Python.  Over the last beats a contraction model, if given,
is advanced from Python one step at a time beside it.
"""

import torch

from torchcor.electrophysiology.translator import CellProgram


class PrePace:
    """Pace one cell of an ionic model to steady state and make that its initial state.

    Parameters
    ----------
    cycle_length:
        Time between stimuli (ms).
    beats:
        Number of beats paced.
    stimulus:
        Stimulus strength, in the units of the model's ``dV/dt`` (mV/ms for
        physiological models).
    duration:
        Stimulus duration (ms), from the start of each cycle.
    contraction_beats:
        With a contraction model passed to the call, the number of final beats
        over which it is advanced beside the cell, at fixed length.
    calcium:
        ``calcium(model)`` returning cytosolic calcium in micromolar, for a
        model without a ``calcium()`` method.  Needed only for a contraction
        model and for :attr:`history`.

    After a call, :attr:`history` lists ``(beat, peak, diastolic)`` calcium
    (uM) of every beat, from which convergence can be judged; the peak is
    sampled every 0.5 ms.
    """

    def __init__(self, cycle_length, beats=200, stimulus=60.0, duration=1.0,
                 contraction_beats=3, calcium=None):
        if cycle_length <= 0 or beats < 1 or duration <= 0:
            raise ValueError("cycle_length and duration must be positive and beats at least 1")
        if duration > cycle_length:
            raise ValueError("the stimulus must be shorter than the cycle")
        self.cycle_length, self.beats = float(cycle_length), int(beats)
        self.stimulus, self.duration = float(stimulus), float(duration)
        self.contraction_beats = int(contraction_beats)
        self.calcium = calcium
        self.history = []

    def __call__(self, model, contraction=None):
        """Pace one cell of ``model`` and set its ``state_values`` to the paced state.

        ``model`` is an ionic model with its parameters already set.  If
        ``contraction`` is given -- a contraction model of one node, such as
        ``LandModel(1, parameters=...)`` -- it is advanced beside the cell at
        stretch 1 over the last ``contraction_beats`` beats and keeps its paced
        state.  Returns ``model``, which now starts every cell from that state.

        The pacing runs on the CPU; both models return to their own device after
        it, and ``model`` builds its cells there at its next ``initialize``.
        """
        cpu = torch.device("cpu")
        devices = (model.device, None if contraction is None else contraction.device)
        model.device = cpu
        if contraction is not None:
            self._move(contraction, cpu)
        try:
            return self._pace(model, contraction)
        finally:
            model.device = devices[0]
            if contraction is not None:
                self._move(contraction, devices[1])

    @staticmethod
    def _move(contraction, device):
        """Move a contraction model's state, and any per-node parameters, to ``device``."""
        contraction.state = contraction.state.to(device)
        contraction.device = torch.device(device)
        parameters = getattr(contraction, "p", None)
        for name, value in (vars(parameters).items() if parameters is not None else ()):
            if isinstance(value, torch.Tensor):
                setattr(parameters, name, value.to(device))

    def _pace(self, model, contraction):
        dt = float(model.dt)
        steps = int(round(self.cycle_length / dt))
        pulse = int(round(self.duration / dt))
        sample = max(1, int(round(0.5 / dt))) if self._tracks(model) else 0
        vm, driver = model.initialize(1), None
        if contraction is not None:
            from torchcor.electromechanics.coupling import ActiveTensionDriver
            contraction.steady_state(self._calcium(model))
            driver = ActiveTensionDriver(contraction, stretch=1.0)
        calcium = self._calcium if (sample or driver is not None) else None
        program = CellProgram(model, vm, calcium=calcium)
        program.load(model, vm)
        coupled = self.beats - self.contraction_beats if driver is not None else self.beats
        self.history = []
        for beat in range(self.beats):
            if beat < coupled:                    # the whole beat in C
                peak, diastolic = program.beat(steps, pulse, self.stimulus, sample)
            else:                                 # one C step at a time, driving the contraction model
                peak = 0.0
                for k in range(steps):
                    _, diastolic = program.beat(1, int(k < pulse), self.stimulus, 0)
                    driver((beat * steps + k + 1) * dt, None,
                           torch.full((1,), diastolic, dtype=contraction.dtype))
                    if sample and k % sample == 0:
                        peak = max(peak, diastolic)
            if sample:
                self.history.append((beat + 1, peak, diastolic))
        vm = program.store(model, vm)
        model.state_values = {"V": float(vm), **{name: float(getattr(model, name))
                                                 for name in model.state_variables}}
        return model

    def save_state(self, path, model, contraction=None):
        """Save ``model``'s ``state_values``, and a one-node ``contraction`` model's
        state, to ``path``, with the model's class and how it was paced."""
        torch.save({"model": type(model).__name__, "state_values": dict(model.state_values),
                    "contraction": None if contraction is None else contraction.state[:, 0].cpu(),
                    "pacing": dict(cycle_length=self.cycle_length, beats=self.beats,
                                   stimulus=self.stimulus, duration=self.duration)}, path)

    @staticmethod
    def load_state(path, model):
        """Set ``model``'s ``state_values`` from :meth:`save_state`'s ``path``; returns the
        saved contraction state, or ``None``.  ``model`` must be of the saved class."""
        saved = torch.load(path)
        if saved["model"] != type(model).__name__:
            raise ValueError(f"{path} holds a {saved['model']} state, "
                             f"not {type(model).__name__}")
        if set(saved["state_values"]) != set(model.state_values):
            raise ValueError(f"{path} does not hold the state variables of {type(model).__name__}")
        model.state_values = saved["state_values"]
        return saved["contraction"]

    # ----- calcium, in micromolar -----
    def _tracks(self, model):
        return self.calcium is not None or hasattr(model, "calcium")

    def _calcium(self, model):
        if self.calcium is not None:
            return self.calcium(model)
        if not hasattr(model, "calcium"):
            raise ValueError(f"{type(model).__name__} has no calcium(); "
                             "pass calcium=lambda model: ... (uM)")
        return model.calcium()
