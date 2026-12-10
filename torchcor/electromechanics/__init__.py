"""Electromechanics for TorchCor: calcium to tension, tension to motion.

Built on :mod:`torchcor.mechanics`, which solves the solid on its own -- meshes
and .pts/.elem/.lon mesh files, materials, assembly, solvers, dynamics, unloading and VTK
output all live there.  This package adds what couples electrophysiology to
it.  Things are imported from the module they belong to:

=========================================  =======================================
``torchcor.electromechanics.land``         Land (2017) active contraction model
``torchcor.electromechanics.hmt``          Hunter, McCulloch and ter Keurs (1998)
                                           active contraction model
``torchcor.electromechanics.hns``          Hunter, Nash and Sands (1997) steady-
                                           state active tension
``torchcor.electromechanics.material``     Stabilized active stress, a mechanics
                                           material driven by contraction
``torchcor.electromechanics.transfer``     Fields between nodes and cells; fibre
                                           stretch
``torchcor.electromechanics.regions``      One ionic region per mesh node
``torchcor.electromechanics.coupling``     Electrophysiology -> contraction ->
                                           mechanics, and stretch back
``torchcor.electromechanics.heart``        Cavities, closed-loop circulation, and
                                           everything stepped together
=========================================  =======================================

A contraction model is anything with ``step(calcium, stretch, dlam_dt, dt)``,
``tension(stretch)``, ``checkpoint()`` and ``restore(state)``.  ``LandModel``,
``HMTModel`` and ``HNSModel`` all are, so any can replace another; the
coupling is written against that contract, not against any one model.

Isometric, with a prescribed calcium::

    from torchcor.electromechanics.land import LandModel

    land = LandModel(n_nodes, device="cuda")
    land.steady_state(calcium=0.1, stretch=1.0)
    tension = land.step(calcium, stretch=1.0, dlam_dt=0.0, dt=0.01)

A heart driven by electrophysiology, its cavities coupled to a circulation
(``demo/em/run_parameter_file.py`` is the complete example)::

    from torchcor.electromechanics.coupling import ActiveTensionDriver, HeldStretch
    from torchcor.electromechanics.heart import (CavityMechanics, CavityPressures,
                                                 ElectromechanicsRunner)

    driver = ActiveTensionDriver(land, stretch=HeldStretch(ep.n_nodes))
    heart = CavityMechanics(coupling, loads, surfaces, dynamic=dynamic)
    pressures = CavityPressures(circulation, p0, heart.volumes(), compliance)
    runner = ElectromechanicsRunner(driver, heart, pressures, next_solve)
    runner.start(contraction_stretch, interval)
    ep.solve(on_step=runner, record=False)

Here ``coupling`` is an :class:`~torchcor.electromechanics.coupling.ActiveStressCoupling`
on a mechanics problem whose material is a
:class:`~torchcor.electromechanics.material.StabilizedActiveStressMaterial`.
Electrophysiology drives the mechanics; nothing here feeds the deformation
back into the electrophysiology.
"""

from torchcor.electromechanics import coupling, heart, hmt, hns, land, material, regions, transfer

__all__ = ["coupling", "heart", "hmt", "hns", "land", "material", "regions", "transfer"]
