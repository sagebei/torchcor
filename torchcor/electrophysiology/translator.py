"""Translate an ionic model's update into C, to pace a single cell at compiled speed.

The tissue solvers step a cell model through PyTorch, which suits millions of
nodes; for the one cell :class:`~torchcor.electrophysiology.PrePace` drives, a
0.02 ms step costs tens of microseconds of call overhead against about one of
arithmetic.  :class:`CellProgram` traces the model's own ``differentiate``
(and its calcium) once, writes the traced graph as straight-line C, wraps it in
a loop over the steps of a beat and compiles it, so a beat runs in C with the
same updates, in the same order, as stepping the model from Python: forward
Euler on the voltage, ``V += dt * dV/dt`` (plus ``dt * stimulus`` during the
pulse), and the model's own updates of the other states.  Lookup tables are
passed to the C code unchanged; the model itself is not modified.

    vm = model.initialize(1)
    program = CellProgram(model, vm)          # trace, translate, compile (cached)
    program.load(model, vm)                   # the model's state into the program
    peak, end = program.beat(41650, 50, 60.0, 25)
    vm = program.store(model, vm)             # and back

A C++ compiler is needed at run time (``torch.utils.cpp_extension``).  The
compiled module is cached under a hash of its source, so a model with the same
parameters is compiled only once.
"""

import hashlib
import math

import torch
from torch.fx.experimental.proxy_tensor import make_fx

aten = torch.ops.aten

_C_TYPE = {torch.float64: "double", torch.float32: "float", torch.int64: "int64_t",
           torch.int32: "int32_t", torch.bool: "bool"}
_BINARY = {aten.add.Tensor: "+", aten.sub.Tensor: "-", aten.mul.Tensor: "*", aten.div.Tensor: "/",
           aten.add.Scalar: "+", aten.sub.Scalar: "-", aten.mul.Scalar: "*", aten.div.Scalar: "/",
           aten.lt.Scalar: "<", aten.le.Scalar: "<=", aten.gt.Scalar: ">", aten.ge.Scalar: ">=",
           aten.lt.Tensor: "<", aten.le.Tensor: "<=", aten.gt.Tensor: ">", aten.ge.Tensor: ">=",
           aten.eq.Scalar: "==", aten.ne.Scalar: "!=", aten.eq.Tensor: "==", aten.ne.Tensor: "!=",
           aten.bitwise_or.Tensor: "||", aten.bitwise_and.Tensor: "&&",
           aten.logical_or.default: "||", aten.logical_and.default: "&&"}
_UNARY = {aten.exp.default: "exp", aten.expm1.default: "expm1", aten.log.default: "log",
          aten.log1p.default: "log1p", aten.sqrt.default: "sqrt", aten.abs.default: "fabs",
          aten.tanh.default: "tanh", aten.floor.default: "floor", aten.ceil.default: "ceil"}
_SAME = {aten.unsqueeze.default, aten.view.default, aten.reshape.default, aten.squeeze.dim,
         aten.alias.default, aten.clone.default}


class _Value:
    """A traced value in C: a scalar expression, or an array of ``n`` entries."""

    def __init__(self, code, ctype, n=1, table=None):
        self.code, self.ctype, self.n, self.table = code, ctype, n, table

    def at(self, j):
        return self.code if self.n == 1 else f"{self.code}[{j}]"


def _literal(x, ctype):
    if isinstance(x, bool):
        return "1" if x else "0"
    if ctype in ("int64_t", "int32_t") and float(x).is_integer():
        return f"(({ctype}){int(x)})"
    if math.isinf(x):
        return "INFINITY" if x > 0 else "-INFINITY"
    return f"(({ctype}){float(x)!r})"


def _translate(graph_module, inputs, outputs, tables):
    """C statements reading ``inputs[i]`` for the graph's i-th placeholder and writing
    its i-th output to ``outputs[i]``; tables (constants) are appended to ``tables``."""
    env, lines, placeholder, seen = {}, [], 0, {}

    def value(a, ctype):
        return a if isinstance(a, _Value) else _Value(_literal(a, ctype), ctype)

    for node in graph_module.graph.nodes:
        if node.op == "placeholder":
            env[node] = _Value(inputs[placeholder], "double")
            placeholder += 1
            continue
        if node.op == "output":
            for i, out in enumerate(node.args[0]):
                lines.append(f"{outputs[i]} = (double)({env[out].at(0)});")
            continue
        if node.op == "get_attr":
            t = getattr(graph_module, node.target)
            if t.numel() == 1:
                env[node] = _Value(_literal(t.item(), "double"), "double")
            else:
                if t.dim() != 2:
                    raise NotImplementedError(f"constant of shape {tuple(t.shape)}")
                key = (t.data_ptr(), tuple(t.shape))
                if key not in seen:
                    seen[key] = len(tables)
                    tables.append(t.detach().to("cpu", torch.float64).contiguous())
                env[node] = _Value(f"tab{seen[key]}", "double", table=t.shape[1])
            continue
        if node.op != "call_function":
            raise NotImplementedError(node.format_node())

        meta = node.meta.get("val")
        if not isinstance(meta, torch.Tensor) or meta.dtype not in _C_TYPE:
            raise NotImplementedError(node.format_node())
        ctype, n = _C_TYPE[meta.dtype], meta.numel()
        f, args = node.target, node.args
        arg = lambda a: env[a] if isinstance(a, torch.fx.Node) else a
        name = f"t{len(env)}"

        if f in _SAME or (f is aten.slice.Tensor and arg(args[0]).n == n):
            env[node] = arg(args[0])
            continue
        if f is aten.index.Tensor:                    # a row of a lookup table
            table, (index,) = arg(args[0]), args[1]
            if table.table is None or n != table.table:
                raise NotImplementedError(node.format_node())
            row = f"{table.code} + (int64_t)({arg(index).at(0)}) * {table.table}"
            if n == 1:                                # a one-column table: the entry itself
                lines.append(f"const double {name} = *({row});")
            else:
                lines.append(f"const double* {name} = {row};")
            env[node] = _Value(name, "double", n)
            continue
        if f is aten.select.int:                      # one entry of a row
            source, j = arg(args[0]), args[2]
            env[node] = source if n == source.n else _Value(source.at(j % source.n), source.ctype)
            continue

        if f in _BINARY:
            if node.kwargs.get("alpha", 1) != 1 or len(args) > 2:
                raise NotImplementedError(node.format_node())
            x, y = arg(args[0]), arg(args[1])
            if _BINARY[f] in "+-*/":
                operand = ctype
            else:                                     # compare in the operands' type
                operand = _promote(*(v.ctype for v in (x, y) if isinstance(v, _Value)))
            a, b = value(x, operand), value(y, operand)
            compute = ctype if _BINARY[f] in "+-*/" else _promote(a.ctype, b.ctype)
            expr = lambda j: (f"({compute})({a.at(j)}) {_BINARY[f]} ({compute})({b.at(j)})")
        elif f in _UNARY:
            a = value(arg(args[0]), ctype)
            expr = lambda j: f"std::{_UNARY[f]}(({ctype})({a.at(j)}))"
        elif f is aten.neg.default:
            a = value(arg(args[0]), ctype)
            expr = lambda j: f"-({a.at(j)})"
        elif f is aten.reciprocal.default:
            a = value(arg(args[0]), ctype)
            expr = lambda j: f"({ctype})1 / ({ctype})({a.at(j)})"
        elif f is aten.rsub.Scalar:                   # other - input
            a, b = value(arg(args[0]), ctype), value(arg(args[1]), ctype)
            expr = lambda j: f"({ctype})({b.at(j)}) - ({ctype})({a.at(j)})"
        elif f in (aten.pow.Tensor_Scalar, aten.pow.Scalar, aten.pow.Tensor_Tensor):
            a, b = value(arg(args[0]), ctype), value(arg(args[1]), ctype)
            expr = lambda j: f"std::pow(({ctype})({a.at(j)}), ({ctype})({b.at(j)}))"
        elif f is aten.where.self:
            c, a, b = (value(arg(x), ctype) for x in args)
            expr = lambda j: f"({c.at(j)}) ? ({ctype})({a.at(j)}) : ({ctype})({b.at(j)})"
        elif f in (aten.clamp.default, aten.clamp_min.default, aten.clamp_max.default):
            a = value(arg(args[0]), ctype)
            lo = args[1] if f is not aten.clamp_max.default else None
            hi = (args[2] if len(args) > 2 else node.kwargs.get("max")) \
                if f is aten.clamp.default else (args[1] if f is aten.clamp_max.default else None)
            lo = node.kwargs.get("min", lo)

            def expr(j, a=a, lo=lo, hi=hi):
                e = f"({ctype})({a.at(j)})"
                if lo is not None:
                    e = f"({e} < {_literal(lo, ctype)} ? {_literal(lo, ctype)} : {e})"
                if hi is not None:
                    e = f"({e} > {_literal(hi, ctype)} ? {_literal(hi, ctype)} : {e})"
                return e
        elif f in (aten._to_copy.default, aten.to.dtype):
            a = value(arg(args[0]), ctype)
            expr = lambda j: f"({ctype})({a.at(j)})"
        elif f is aten.full_like.default:
            expr = lambda j, v=args[1]: _literal(v, ctype)
        elif f is aten.scalar_tensor.default:
            expr = lambda j, v=args[0]: _literal(v, ctype)
        else:
            raise NotImplementedError(node.format_node())

        if n == 1:
            lines.append(f"const {ctype} {name} = {expr(0)};")
        else:
            lines.append(f"{ctype} {name}[{n}];")
            lines.append(f"for (int j = 0; j < {n}; ++j) {name}[j] = {expr('j')};")
        env[node] = _Value(name, ctype, n)
    return lines


def _promote(*ctypes):
    order = ["bool", "int32_t", "int64_t", "float", "double"]
    return max(ctypes, key=order.index)


class CellProgram:
    """One cell of an ionic model, compiled to C, advanced a beat (or any number
    of steps) per call.

    Parameters
    ----------
    model:
        An ionic model with its parameters set, initialised for one cell
        (``vm = model.initialize(1)``); it is traced, not modified.
    vm:
        Its membrane voltage, as ``initialize`` returned it.
    calcium:
        ``calcium(model)`` returning cytosolic calcium (uM) from the model's state,
        or ``None`` when calcium is not followed.
    """

    def __init__(self, model, vm, calcium=None):
        self.names = list(model.state_variables)
        self.dt = float(model.dt)
        saved = self._snapshot(model)
        try:
            states = [getattr(model, k) for k in self.names]
            step = make_fx(self._pure_step(model))(vm, *states)
            moved = [k for k, v in self._snapshot(model).items()
                     if v is not saved.get(k) and k not in self.names]
            if moved:           # the step keeps state the model does not list
                raise NotImplementedError(f"differentiate also updates {moved}")
            ca = None if calcium is None else make_fx(self._pure_calcium(model, calcium))(*states)
        finally:
            self._restore(model, saved)
        n = len(self.names) + 1
        tables = []
        rhs = _translate(step, [f"x[{i}]" for i in range(n)], [f"y[{i}]" for i in range(n)], tables)
        cal = (["*c = 0.0;"] if ca is None else
               _translate(ca, [f"x[{i + 1}]" for i in range(n - 1)], ["*c"], tables))
        self.tables = tables
        self.state = torch.zeros(n, dtype=torch.float64)
        self._run = self._compile(type(model).__name__, n, rhs, cal, len(tables))

    # ----- the model's state in and out -----
    def load(self, model, vm):
        """Take ``model``'s state, and the membrane voltage ``vm``, into the program."""
        self.state = torch.tensor([float(vm)] + [float(getattr(model, k)) for k in self.names],
                                  dtype=torch.float64)

    def store(self, model, vm):
        """Write the program's state into ``model``; returns its membrane voltage, shaped
        like ``vm``."""
        for k, v in zip(self.names, self.state[1:].tolist()):
            setattr(model, k, torch.full_like(getattr(model, k), v))
        return torch.full_like(vm, float(self.state[0]))

    def beat(self, steps, pulse, stimulus, sample):
        """Advance ``steps`` steps, stimulating over the first ``pulse``; returns the peak
        calcium, sampled every ``sample`` steps (0: not sampled), and the calcium at the end."""
        out = torch.zeros(2, dtype=torch.float64)
        self._run(self.state, out, self.tables, int(steps), int(pulse), float(stimulus),
                  self.dt, int(sample))
        return float(out[0]), float(out[1])

    # ----- tracing -----
    def _pure_step(self, model):
        names, rhs = self.names, type(model).differentiate.__get__(model)

        def step(V, *states):
            for k, s in zip(names, states):
                setattr(model, k, s)
            return (rhs(V), *[getattr(model, k) for k in names])
        return step

    def _pure_calcium(self, model, calcium):
        names = self.names

        def cal(*states):
            for k, s in zip(names, states):
                setattr(model, k, s)
            return (calcium(model),)
        return cal

    @staticmethod
    def _snapshot(model):
        return {k: v for k, v in vars(model).items() if isinstance(v, torch.Tensor)}

    @staticmethod
    def _restore(model, saved):
        for k, v in saved.items():
            setattr(model, k, v)

    # ----- C -----
    @staticmethod
    def _compile(model_name, n, rhs, cal, n_tables):
        from torch.utils.cpp_extension import load_inline
        body = "\n    ".join(rhs)
        calcium = "\n    ".join(cal)
        tables = "\n    ".join(f"const double* tab{i} = tabs[{i}].data_ptr<double>();"
                               for i in range(n_tables))
        args = ", ".join(f"const double* tab{i}" for i in range(n_tables))
        pass_tables = "".join(f", tab{i}" for i in range(n_tables))
        src = f"""
#include <torch/extension.h>
#include <cmath>
#include <vector>

static inline void rhs(const double* x, double* y{', ' + args if args else ''}) {{
    {body}
}}

static inline void calcium(const double* x, double* c{', ' + args if args else ''}) {{
    {calcium}
}}

void run(torch::Tensor S, torch::Tensor out, std::vector<torch::Tensor> tabs, int64_t steps,
         int64_t pulse, double stimulus, double dt, int64_t sample) {{
    double* s = S.data_ptr<double>();
    {tables}
    double x[{n}], y[{n}], c = 0.0, peak = 0.0;
    for (int i = 0; i < {n}; ++i) x[i] = s[i];
    for (int64_t k = 0; k < steps; ++k) {{
        rhs(x, y{pass_tables});
        x[0] = x[0] + dt * y[0];
        if (k < pulse) x[0] = x[0] + dt * stimulus;
        for (int i = 1; i < {n}; ++i) x[i] = y[i];
        if (sample > 0 && k % sample == 0) {{
            calcium(x, &c{pass_tables});
            if (c > peak) peak = c;
        }}
    }}
    calcium(x, &c{pass_tables});
    for (int i = 0; i < {n}; ++i) s[i] = x[i];
    double* o = out.data_ptr<double>();
    o[0] = peak;
    o[1] = c;
}}
"""
        tag = hashlib.sha1(src.encode()).hexdigest()[:12]
        module = load_inline(f"torchcor_cell_{model_name}_{tag}", cpp_sources=src,
                             functions=["run"], extra_cflags=["-O2"], verbose=False)
        return module.run
