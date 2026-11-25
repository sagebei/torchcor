import torch
import torchcor as tc

@torch.jit.script
class AlievPanfilov:
    """
    Aliev-Panfilov two-variable model:
      Rubin R. Aliev & Alexander V. Panfilov (1996)
      "A simple two-variable model of cardiac excitation"
      Chaos, Solitons & Fractals, 7(3), 293–301.

    Variables:
      Vm  : membrane potential (mV)
      Vrec: recovery variable V (dimensionless)

      U = (Vm - vm_rest) / vm_norm

      diff_V  = -(eps + mu1 * V/(mu2 + U)) * ( V + K*U*(U - a - 1) ) / t_norm
      Iion    = ( K*U*(U - a)*(U - 1) + U*V ) * touAcm2
    """

    def __init__(
        self,
        dt: float,
        device: torch.device=tc.get_device(), 
        dtype: torch.dtype=torch.float64
    ):
        self.name = "AlievPanfilov"
        self.dt = dt
        self.device = device
        self.dtype = dtype
        

        # ----- Normalisation constants -----
        self.t_norm  = 12.9
        self.vm_norm = 100.0
        self.vm_rest = -80.0
        self.touAcm2 = 100.0 / 12.9    # vm_norm / t_norm: scales the normalised current to mV/ms

        # Model parameters
        self.K = 8.0
        self.epsilon = 0.002
        self.a = 0.15
        self.mu1 = 0.2
        self.mu2 = 0.3

        # State variable, one value per node after initialize()
        self.Vrec = torch.tensor(0.0, device=device, dtype=dtype)  # recovery variable

        if not torch.jit.is_scripting():
            self.differentiate = torch.compile(
                self.differentiate,
                fullgraph=True,
                options={"triton.cudagraphs": False},
            )
        # the initial membrane voltage and state variables, in the units the model
        # integrates them in: initialize() starts every cell from these values
        self.state_values = {"V": self.vm_rest, "Vrec": 0.0}
        self.state_variables = list(self.state_values.keys())[1:]     # all but V

    # ----------------------------------------------------
    # Initialisation
    # ----------------------------------------------------
    def initialize(self, n_nodes: int):
        """
        Vm initialised to Vm_rest (U=0)
        Recovery variable V initialised to 0
        """
        Vm0 = torch.full((n_nodes,), self.state_values["V"], device=self.device, dtype=self.dtype)
        self.Vrec = torch.full((n_nodes,), self.state_values["Vrec"], device=self.device,
                               dtype=self.dtype)
        return Vm0

    # ----------------------------------------------------
    # Normalised voltage
    # ----------------------------------------------------
    def U_from_Vm(self, Vm: torch.Tensor) -> torch.Tensor:
        return (Vm - self.vm_rest) / self.vm_norm

    # ----------------------------------------------------
    # Time derivatives
    # ----------------------------------------------------
    def differentiate(self, Vm: torch.Tensor) -> torch.Tensor:
        """
        Advances the recovery variable by one forward Euler step of dt and
        returns the ionic part of dVm/dt (mV/ms), i.e. -Iion.
        """
        U = self.U_from_Vm(Vm)  # dimensionless

        # ----- Recovery variable derivative dV/dt -----
        dV = -(self.epsilon + self.mu1 * self.Vrec / (self.mu2 + U)) \
             * (self.Vrec + self.K * U * (U - self.a - 1.0)) / self.t_norm

        # Forward Euler update of the recovery variable
        self.Vrec = self.Vrec + self.dt * dV

        # ----- Ionic current (dimensional) -----
        Iion = (self.K * U * (U - self.a) * (U - 1.0) + U * self.Vrec) * self.touAcm2

        # dVm/dt = -Iion
        return -Iion



if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import numpy as np

    dt = 0.02
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ionic = AlievPanfilov(
        dt=dt,
        device=device,
        dtype=torch.float64
    )

    Vm = ionic.initialize(n_nodes=1)

    V_list = []
    t = 0.0
    stim_amp = 40.0  # applied stimulus, mV/ms

    for _ in range(int(400/dt)):
        V_list.append([t, Vm.item()])

        dVm = ionic.differentiate(Vm)
        Vm = Vm + dt * (dVm)

        # external stimulus for first 2 ms
        if 0 <= t <= 2.0:
            Vm = Vm + dt * stim_amp

        t += dt

    V_list = np.array(V_list)

    plt.figure()
    plt.plot(V_list[:, 0], V_list[:, 1])
    plt.xlabel("Time (ms)")
    plt.ylabel("Vm (mV)")
    plt.title("Aliev–Panfilov Action Potential")
    plt.grid()
    plt.savefig("aliev_panfilov.png")
