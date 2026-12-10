import torch
from scipy import signal

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")


def twelve_lead(phi, dt, lowpass=100.0, highpass=0.01, order=2):
    # phi: (frames, 10) potentials at electrodes V1-V6, RA, LA, RL, LL (RL unused), e.g. from phie_recovery;
    # dt: time between frames (ms); lowpass, highpass: zero-phase Butterworth cut-offs (Hz), None to skip
    phi = torch.as_tensor(phi)
    x = phi.detach().cpu().double()
    V, RA, LA, LL = x[:, :6], x[:, 6], x[:, 7], x[:, 9]
    wct = (RA + LA + LL) / 3                                                      # Wilson central terminal
    ecg = torch.stack([LA - RA, LL - RA, LL - LA,                                 # I, II, III
                       RA - (LA + LL) / 2, LA - (RA + LL) / 2, LL - (RA + LA) / 2,   # aVR, aVL, aVF
                       *(V - wct[:, None]).unbind(1)], dim=1).numpy()             # V1-V6

    fs = 1000.0 / dt                                                              # sampling rate (Hz)
    if lowpass is not None and lowpass < fs / 2:                                  # nothing above fs/2 to remove
        sos = signal.butter(order, lowpass, "lowpass", fs=fs, output="sos")
        ecg = signal.sosfiltfilt(sos, ecg, axis=0)
    if highpass is not None:
        sos = signal.butter(order, highpass, "highpass", fs=fs, output="sos")
        ecg = signal.sosfiltfilt(sos, ecg, axis=0)
    return dict(zip(LEADS, torch.from_numpy(ecg.copy()).to(phi).unbind(1)))
