"""Cardiac mechanics for TorchCor: GPU finite-strain hyperelasticity.

Import each class from the module it belongs to:

=====================================  ==================================================
``torchcor.mechanics.mesh``            Geometry, surfaces, point location, cavity volumes
``torchcor.mechanics.elements``        Shape functions and integration rules
``torchcor.mechanics.material``        Constitutive laws, fibre frames, active stress
``torchcor.mechanics.boundary``        Prescribed displacements and applied loads
``torchcor.mechanics.assembly``        Global residual and tangent
``torchcor.mechanics.linear``          Krylov solvers
``torchcor.mechanics.preconditioner``  Jacobi, block Jacobi, algebraic multigrid
``torchcor.mechanics.solver``          Load stepping, Newton, convergence, recovery
``torchcor.mechanics.dynamics``        First-order generalized-alpha integration
``torchcor.mechanics.unloading``       Stress-free reference (inverse elastostatics)
``torchcor.mechanics.visualisation``   VTK and PNG output
``torchcor.mechanics.simulator``       :class:`Mechanics`, the high-level entry point
=====================================  ==================================================

:class:`Mechanics` and :class:`FirstOrderDynamicSolver` are re-exported here::

    from torchcor.mechanics import Mechanics
    from torchcor.mechanics.mesh import StructuredBoxMesh
    from torchcor.mechanics.material import GuccioneMaterial, IsochoricMaterial
    from torchcor.mechanics.boundary import DirichletBC, FollowerPressure

    mesh = StructuredBoxMesh((0, 0, 0), (10, 1, 1), (40, 4, 4),
                             order=2, device="cuda")
    material = IsochoricMaterial(GuccioneMaterial(C=2, bf=8, bt=2, bfs=4))
    sim = Mechanics(mesh, material, boundary=[
        DirichletBC.on_surface(mesh, "x-"),
        FollowerPressure.on_surface(mesh, "z-", 0.004)])
    u = sim.solve()
"""

import warnings

# All sparse matrices here are CSR; silence PyTorch's beta notice once.
warnings.filterwarnings(
    "ignore", category=UserWarning,
    message="Sparse CSR tensor support is in beta state")

from torchcor.mechanics import (
    assembly,
    boundary,
    elements,
    linear,
    material,
    mesh,
    simulator,
    solver,
    dynamics,
    unloading,
    visualisation,
)
from torchcor.mechanics.simulator import Mechanics
from torchcor.mechanics.dynamics import FirstOrderDynamicSolver

__all__ = [
    "Mechanics",
    "FirstOrderDynamicSolver",
    "assembly",
    "boundary",
    "elements",
    "linear",
    "material",
    "mesh",
    "simulator",
    "solver",
    "dynamics",
    "unloading",
    "visualisation",
]
