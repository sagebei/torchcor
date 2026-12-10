import ast
import re
import numpy as np
import pandas as pd
from typing import List, Union
import matplotlib.pyplot as plt

from torchcor.signalanalysis.signalanalysis import general
from torchcor.signalanalysis import tools
from torchcor.signalanalysis import signalplot
from torchcor.signalanalysis.io import igb


class Ecg(general.Signal):
    """12-lead ECG recording, a :class:`~torchcor.signalanalysis.signalanalysis.general.Signal` subclass

    See Also
    --------
    :py:class:`torchcor.signalanalysis.signalanalysis.general.Signal`

    Methods
    -------
    read(filename, normalise=False)
        Reads in the data from the file. Called upon initialisation
    read_ecg_from_wfdb(filename, sample_rate, comments_file=None, normalise=False)
        Reads data from a WFDB record, e.g. from the Lobachevsky ECG database
        (https://physionet.org/content/ludb/1.0.1/)
    get_rms(preprocess_data=None, drop_columns=None, unipolar_only=True)
        Calculates the RMS of the leads
    get_qrs_start(unipolar_only=True, min_separation=50, plot_result=False)
        Calculates the start of the QRS complex for each beat
    plot(separate_beats=False, separate_figs=False)
        Plots the signal or its beats
    """

    def __init__(self,
                 filename: str,
                 **kwargs):
        """Read the ECG from `filename` and split it into beats

        :meth:`read` resets `filter` to None, so no filter is applied even if one is passed.

        Parameters
        ----------
        filename : str
            Location of data

        Other Parameters
        ----------------
        dt : float
            Sampling interval (ms). Required for .igb files
        sample_rate : float
            Sampling rate (Hz). Required for WFDB records

        See Also
        --------
        :py:meth:`torchcor.signalanalysis.signalanalysis.general.Signal.__init__` : Base initialisation method
        :py:meth:`torchcor.signalanalysis.signalanalysis.ecg_QS.Ecg.read` : Reads the data from the file into the object
        """
        super(Ecg, self).__init__(**kwargs)

        # Minimum requirements for an ECG - the raw data, and the file from which it is derived
        self.filename = filename
        self.read(filename, **kwargs)
        if self.filter is not None:
            self.apply_filter(**kwargs)
        self.get_beats()

    def read(self,
             filename: str,
             normalise: bool = False,
             **kwargs):
        """Reads in the data from the file. Called upon initialisation

        Files ending in igb, csv or dat are read by the matching module-level reader; any other `filename` is read
        as a WFDB record.

        Parameters
        ----------
        filename : str
            Data file, or base name of a WFDB record
        normalise : bool, optional
            Whether to scale each lead to a maximum absolute value of 1, default=False

        See Also
        --------
        torchcor.signalanalysis.signalanalysis.ecg_QS.Ecg.read_ecg_from_wfdb : underlying read method for wfdb files
        """

        # Reset all attributes (including `filename` and `filter`) before reading
        super().reset()

        if filename.endswith("igb"):
            self.data = read_ecg_from_igb(filename, normalise=normalise, **kwargs)
        elif filename.endswith("csv"):
            self.data = read_ecg_from_csv(filename, normalise=normalise)
        elif filename.endswith("dat"):
            self.data = read_ecg_from_dat(filename, normalise=normalise)
        else:
            self.read_ecg_from_wfdb(filename, normalise=normalise, **kwargs)
        self.data_source = filename
        self.normalised = normalise

    def read_ecg_from_wfdb(self,
                           filename: str,
                           sample_rate: float,
                           comments_file: str = None,
                           normalise: bool = False):
        """Read data from a waveform database file format

        Parameters
        ----------
        filename : str
            Base filename of the record (e.g. /path/to/data/1 for /path/to/data/1.{dat, hea})
        sample_rate : float
            Sampling rate (Hz), e.g. 500; the time index is built in ms
        comments_file : str, optional
            .csv file containing additional data for the ECG, if available
        normalise : bool, optional
            Whether to normalise all individual leads, default=False

        Notes
        -----
        The waveform database format is used by several ECG repositories on www.physionet.org. Values that differ
        between datasets have no defaults; the reading of `comments_file` is specific to PTB-XL. Values for known
        datasets:

        * Lobachevsky

            * sample_rate = 500

        * PTB-XL

            * sample_rate = 100 if from records100/*/*_lr
            * sample_rate = 500 if from records500/*/*_hr
            * comments_file = 'ptbxl_database.csv'
        """
        import wfdb         # optional: needed only to read waveform database files
        data_full = wfdb.rdrecord(filename)

        # Rename the leads to LI, LII, LIII, aVR, aVL, aVF, V1-V6, accepting the spellings below
        lead_poss = dict()
        lead_poss['LI'] = ['LI', 'li', 'I', 'i']
        lead_poss['LII'] = ['LII', 'lii', 'II', 'ii']
        lead_poss['LIII'] = ['LIII', 'liii', 'III', 'iii']
        lead_poss['aVR'] = ['aVR', 'avr', 'AVR']
        lead_poss['aVL'] = ['aVL', 'avl', 'AVL']
        lead_poss['aVF'] = ['aVF', 'avf', 'AVF']
        lead_poss['V1'] = ['V1', 'v1']
        lead_poss['V2'] = ['V2', 'v2']
        lead_poss['V3'] = ['V3', 'v3']
        lead_poss['V4'] = ['V4', 'v4']
        lead_poss['V5'] = ['V5', 'v5']
        lead_poss['V6'] = ['V6', 'v6']
        columns_full = data_full.sig_name
        for key in lead_poss:
            # Find which of the possible entries matches the given data, then find the relevant index before
            # replacing with the accepted value
            lead_match = [temp_lead for temp_lead in lead_poss[key] if temp_lead in columns_full]
            assert len(lead_match) == 1, "Too many lead matches found!"
            lead_index = columns_full.index(lead_match[0])
            columns_full[lead_index] = key

        interval = (1 / sample_rate)*1000
        end_val = data_full.p_signal.shape[0] * interval
        t = np.arange(0, end_val, interval)

        data_temp = pd.DataFrame(data=data_full.p_signal, columns=columns_full, index=t)
        if normalise:
            self.data = data_temp / data_temp.abs().max()
        else:
            self.data = data_temp

        if comments_file is not None:
            comments_data = pd.read_csv(comments_file, index_col='ecg_id')
            comments_data.scp_codes = comments_data.scp_codes.apply(lambda x: ast.literal_eval(x))
            if '_hr' in filename:
                filename_key = 'filename_hr'
            elif '_lr' in filename:
                filename_key = 'filename_lr'
            else:
                raise ValueError("filename isn't working here...")
            temp = [temp_name for temp_name in comments_data[filename_key] if temp_name in filename]
            self.comments.append(comments_data.loc[comments_data[filename_key] == temp[0]])
        self.comments.append(data_full.comments)

    def get_rms(self,
                preprocess_data: pd.DataFrame = None,
                drop_columns: List[str] = None,
                unipolar_only: bool = True):
        """Extend :meth:`~torchcor.signalanalysis.signalanalysis.general.Signal.get_rms` with `unipolar_only`

        Parameters
        ----------
        preprocess_data : pd.DataFrame, optional
            Not used; the RMS is always computed from `self.data`
        drop_columns : list of str, optional
            See :meth:`torchcor.signalanalysis.signalanalysis.general.Signal.get_rms`
        unipolar_only : optional
            Whether to use only unipolar ECG leads to calculate RMS, default=True

        See Also
        --------
        :py:meth:`torchcor.signalanalysis.signalanalysis.general.Signal.get_rms`

        Notes
        -----
        If `unipolar_only` is set to true, then ECG RMS is calculated using only 'unipolar' leads. This uses V1-6,
        and the non-augmented limb leads (VF, VL and VR)

        .. math::
            VF = LL-V_{WCT} = \\frac{2}{3}aVF
        .. math::
            VL = LA-V_{WCT} = \\frac{2}{3}aVL
        .. math::
            VR = RA-V_{WCT} = \\frac{2}{3}aVR
        """
        signal_rms = self.data.copy()
        if unipolar_only and ('V1' in signal_rms.columns):
            signal_rms['VF'] = (2 / 3) * signal_rms['aVF']
            signal_rms['VL'] = (2 / 3) * signal_rms['aVL']
            signal_rms['VR'] = (2 / 3) * signal_rms['aVR']
            signal_rms.drop(['aVF', 'aVL', 'aVR', 'LI', 'LII', 'LIII'], axis=1, inplace=True)
        super(Ecg, self).get_rms(signal_rms, drop_columns=drop_columns)

    def get_qrs_start(self,
                      unipolar_only: bool = True,
                      min_separation: float = 50,
                      plot_result: bool = False):
        """Calculates start of QRS complex using method of Hermans et al. (2017)

        Calculates the start of the QRS complex by a simplified version of the work presented in [1]_, wherein the
        point of maximum second derivative of the ECG RMS signal is used as the start of the QRS complex

        Parameters
        ----------
        unipolar_only : bool, optional
            Whether to use only unipolar leads to calculate RMS, default=True
        min_separation : float, optional
            Time (ms) trimmed from both ends of every beat except the first and last before detection, default=50
        plot_result : bool, optional
            Whether to plot the results for error-checking, default=False

        Returns
        -------
        self.qrs_start : list of float
            QRS start time of each beat

        Notes
        -----
        For the action of unipolar_only, see :func:`torchcor.signalanalysis.signalanalysis.general.get_signal_rms`

        The second derivative is computed with np.gradient(np.gradient()) rather than the faster
        scipy.ndimage.laplace(), which gave edge artefacts.

        References
        ----------
        .. [1] Hermans BJM, Vink AS, Bennis FC, Filippini LH, Meijborg VMF, Wilde AAM, Pison L, Postema PG, Delhaas T,
               "The development and validation of an easy to use automatic QT-interval algorithm,"
               PLoS ONE, 12(9), 1–14 (2017), https://doi.org/10.1371/journal.pone.0184352
        """

        # If individual beats not yet separated, do so now
        if not self.beats:
            self.get_beats()

        # Trim min_separation from both ends of each inner beat, so that the neighbouring beats' peaks are excluded
        beats_short = self.beats.copy()
        for i_beat in range(1, len(beats_short) - 1):
            beat_short = beats_short[i_beat]
            beat_start = beat_short.index[0] + min_separation
            beat_end = beat_short.index[-1] - min_separation
            i_start = np.argmin(abs(beat_short.index - beat_start).values)
            i_end = np.argmin(abs(beat_short.index - beat_end).values)
            beats_short[i_beat] = beats_short[i_beat].iloc[i_start:i_end, :]

        # Perform QRS detection on the individual beats
        ecgs_rms = [general.get_signal_rms(beat_short, unipolar_only=unipolar_only) for beat_short in
                    beats_short]
        ecgs_grad = [pd.Series(np.gradient(np.gradient(ecg_rms)), index=ecg_rms.index) for ecg_rms in ecgs_rms]
        self.qrs_start = [ecg_grad[ecg_grad == ecg_grad.max()].index[0] for ecg_grad in ecgs_grad]

        if plot_result:
            for (ecg_rms, ecg_grad, qrs_start) in zip(ecgs_rms, ecgs_grad, self.qrs_start):
                fig, ax = plt.subplots(2, 1, sharex='all')
                ax[0].plot(ecg_rms)
                ax[0].set_ylabel('ECG_{RMS}')
                ax[1].plot(ecg_grad)
                ax[1].set_ylabel('ECG Sec Der')
                ax[0].axvline(qrs_start, color='k', linestyle='--')
                ax[1].axvline(qrs_start, color='k', linestyle='--')

    def plot(self,
             separate_beats: bool = False,
             separate_figs: bool = False):
        """Plot the ECG with :func:`torchcor.signalanalysis.signalplot.ecg.plot`

        Parameters
        ----------
        separate_beats : bool, optional
            True plots the entire signal; False plots the detected beats, default=False
        separate_figs : bool, optional
            Only used if `separate_beats` is False: True plots each beat on its own figure, False overlays all beats
            on one figure, default=False

        Returns
        -------
        fig, ax
        """
        if separate_beats:
            fig, ax = signalplot.ecg.plot(self.data)
        else:
            if separate_figs:
                fig = list()
                ax = list()
                for beat in self.beats:
                    fig_temp, ax_temp = signalplot.ecg.plot(beat)
                    fig.append(fig_temp)
                    ax.append(ax_temp)
            else:
                fig, ax = signalplot.ecg.plot(self.beats)

        return fig, ax


def read_ecg_from_igb(filename: str,
                      dt: float,
                      normalise: bool = False) -> pd.DataFrame:
    """Compute the 12-lead ECG from the electrode potentials stored in an .igb file

    Parameters
    ----------
    filename : str
        .igb file whose first 10 traces are the potentials at the electrodes V1-V6, RA, LA, RL, LL (in that order)
    dt : float
        Sampling interval (ms) used to build the time index; must lie in (0.1, 50)
    normalise : bool, optional
        Whether or not to normalise the ECG signals on a per-lead basis, default=False

    Returns
    -------
    ecgs : pd.DataFrame
        One column per lead, indexed by time (ms)
    """

    data, _, _ = igb.read(filename)
    electrode_data = get_electrode_phie(data)
    ecg_data = get_ecg_from_electrodes(electrode_data)

    # Add time data
    assert 0.1 < dt < 50, "Looks like dt may not be set in ms..."
    ecg_data['t'] = [i * dt for i in range(len(ecg_data))]
    ecg_data.set_index('t', inplace=True)

    if normalise:
        return tools.maths.normalise_signal(ecg_data)
    else:
        return ecg_data


def read_ecg_from_dat(filename: str,
                      normalise: bool = False) -> pd.DataFrame:
    """Read ECG data from a space-delimited .dat file with columns t, I, II, III, aVR, aVL, aVF, V1-V6

    Parameters
    ----------
    filename : str
        Name/location of the .dat file to read
    normalise : bool, optional
        Whether or not to normalise the ECG signals on a per-lead basis, default=False

    Returns
    -------
    ecg : pd.DataFrame
        Extracted data for the 12-lead ECG
    """
    ecgdata = np.loadtxt(filename, dtype=float,delimiter=' ')

    ecg = pd.DataFrame()
    # Limb Leads
    ecg['LI'] = ecgdata[:, 1]
    ecg['LII'] = ecgdata[:, 2]
    ecg['LIII'] = ecgdata[:, 3]
    # Augmented leads
    ecg['aVR'] = ecgdata[:, 4]
    ecg['aVL'] = ecgdata[:, 5]
    ecg['aVF'] = ecgdata[:, 6]
    # Precordial leads
    ecg['V1'] = ecgdata[:, 7]
    ecg['V2'] = ecgdata[:, 8]
    ecg['V3'] = ecgdata[:, 9]
    ecg['V4'] = ecgdata[:, 10]
    ecg['V5'] = ecgdata[:, 11]
    ecg['V6'] = ecgdata[:, 12]

    ecg['t'] = ecgdata[:, 0]
    ecg.set_index('t', inplace=True)

    if normalise:
        ecg = tools.maths.normalise_signal(ecg)

    return ecg


def read_ecg_from_csv(filename: str,
                      normalise: bool = False) -> pd.DataFrame:
    """Extract ECG data from CSV file exported from St Jude Medical ECG recording

    Parameters
    ----------
    filename : str
        Name/location of the .csv file to read
    normalise : bool, optional
        Whether or not to normalise the ECG signals on a per-lead basis, default=False

    Returns
    -------
    ecg : pd.DataFrame
        Extracted data for the 12-lead ECG

    Notes
    -----
    The table starts on the line after the 'Number of Samples' line, whose value is checked against the number of
    rows read. Its header must name the leads 'I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1'-'V6' and the time 't_ref'.
    The last row is dropped.
    """
    line_count = 0
    with open(filename, 'r') as pFile:
        while True:
            line_count += 1
            line = pFile.readline()
            if 'number of samples' in line.lower():
                n_rows = int(re.search(r'\d+', line).group())
                break
            if not line:
                raise EOFError('Number of Samples entry not found - check file input')
    ecgdata = pd.read_csv(filename, skiprows=line_count, index_col=False)
    ecgdata.drop(ecgdata.tail(1).index, inplace=True)
    n_rows_read, _ = ecgdata.shape
    assert n_rows_read == n_rows, "Mismatch between expected data and read data"

    ecg = pd.DataFrame()
    # Limb Leads
    ecg['LI'] = ecgdata['I'].values
    ecg['LII'] = ecgdata['II'].values
    ecg['LIII'] = ecgdata['III'].values
    # Augmented leads
    ecg['aVR'] = ecgdata['aVR'].values
    ecg['aVL'] = ecgdata['aVL'].values
    ecg['aVF'] = ecgdata['aVF'].values
    # Precordial leads
    ecg['V1'] = ecgdata['V1'].values
    ecg['V2'] = ecgdata['V2'].values
    ecg['V3'] = ecgdata['V3'].values
    ecg['V4'] = ecgdata['V4'].values
    ecg['V5'] = ecgdata['V5'].values
    ecg['V6'] = ecgdata['V6'].values

    ecg['t'] = ecgdata['t_ref'].values
    ecg.set_index('t', inplace=True)

    if normalise:
        ecg = tools.maths.normalise_signal(ecg)

    return ecg


def get_electrode_phie(phie_data: np.ndarray) -> pd.DataFrame:
    """Extract phi_e data corresponding to ECG electrode locations

    Parameters
    ----------
    phie_data : np.ndarray
        Array of shape (n_traces, n_t) whose first 10 rows are the potentials at the electrodes V1, V2, V3, V4, V5,
        V6, RA, LA, RL, LL (in that order)

    Returns
    -------
    electrode_data : pd.DataFrame
        One column per electrode, one row per time step
    """

    electrode_data = pd.DataFrame({'V1': phie_data[0, :],
                                   'V2': phie_data[1, :],
                                   'V3': phie_data[2, :],
                                   'V4': phie_data[3, :],
                                   'V5': phie_data[4, :],
                                   'V6': phie_data[5, :],
                                   'RA': phie_data[6, :],
                                   'LA': phie_data[7, :],
                                   'RL': phie_data[8, :],
                                   'LL': phie_data[9, :]})

    return electrode_data


def get_ecg_from_electrodes(electrode_data: pd.DataFrame) -> pd.DataFrame:
    """Converts electrode phi_e data to ECG lead data

    Precordial leads are referenced to the Wilson central terminal; limb and augmented leads use the standard
    definitions. RL is not used.

    Parameters
    ----------
    electrode_data : pd.DataFrame
        Electrode potentials, columns V1-V6, RA, LA, LL

    Returns
    -------
    ecg : pd.DataFrame
        Columns V1-V6, LI, LII, LIII, aVR, aVL, aVF
    """

    # Wilson Central Terminal
    wct = (electrode_data['LA'] + electrode_data['RA'] + electrode_data['LL']) / 3

    # V leads
    ecg = pd.DataFrame()
    ecg['V1'] = electrode_data['V1'] - wct
    ecg['V2'] = electrode_data['V2'] - wct
    ecg['V3'] = electrode_data['V3'] - wct
    ecg['V4'] = electrode_data['V4'] - wct
    ecg['V5'] = electrode_data['V5'] - wct
    ecg['V6'] = electrode_data['V6'] - wct

    # Einthoven limb leads
    ecg['LI'] = electrode_data['LA'] - electrode_data['RA']
    ecg['LII'] = electrode_data['LL'] - electrode_data['RA']
    ecg['LIII'] = electrode_data['LL'] - electrode_data['LA']

    # Augmented leads
    ecg['aVR'] = electrode_data['RA'] - 0.5 * (electrode_data['LA'] + electrode_data['LL'])
    ecg['aVL'] = electrode_data['LA'] - 0.5 * (electrode_data['RA'] + electrode_data['LL'])
    ecg['aVF'] = electrode_data['LL'] - 0.5 * (electrode_data['LA'] + electrode_data['RA'])

    return ecg


def get_qrs_start(ecgs: Union[pd.DataFrame, List[pd.DataFrame]],
                  unipolar_only: bool = True,
                  plot_result: bool = False) -> List[float]:
    """Calculates start of QRS complex using method of Hermans et al. (2017)

    Calculates the start of the QRS complex by a simplified version of the work presented in [1]_, wherein the point of
    maximum second derivative of the ECG RMS signal is used as the start of the QRS complex

    Parameters
    ----------
    ecgs : pd.DataFrame or list of pd.DataFrame
        ECG data to analyse
    unipolar_only : bool, optional
        Whether to use only unipolar leads to calculate RMS, default=True
    plot_result : bool, optional
        Whether to plot the results for error-checking, default=False

    Returns
    -------
    qrs_starts : list of float
        QRS start times

    Notes
    -----
    For the action of unipolar_only, see :func:`torchcor.signalanalysis.signalanalysis.general.get_signal_rms`

    The second derivative is computed with np.gradient(np.gradient()) rather than the faster
    scipy.ndimage.laplace(), which gave edge artefacts.

    References
    ----------
    .. [1] Hermans BJM, Vink AS, Bennis FC, Filippini LH, Meijborg VMF, Wilde AAM, Pison L, Postema PG, Delhaas T,
           "The development and validation of an easy to use automatic QT-interval algorithm,"
           PLoS ONE, 12(9), 1–14 (2017), https://doi.org/10.1371/journal.pone.0184352"""

    if isinstance(ecgs, pd.DataFrame):
        ecgs = [ecgs]

    ecgs_rms = [general.get_signal_rms(ecg, unipolar_only=unipolar_only) for ecg in ecgs]
    ecgs_grad = [pd.Series(np.gradient(np.gradient(ecg_rms)), index=ecg_rms.index) for ecg_rms in ecgs_rms]
    qrs_starts = [ecg_grad[ecg_grad == ecg_grad.max()].index[0] for ecg_grad in ecgs_grad]

    if plot_result:
        for (ecg_rms, ecg_grad, qrs_start) in zip(ecgs_rms, ecgs_grad, qrs_starts):
            fig, ax = plt.subplots(2, 1, sharex='all')
            ax[0].plot(ecg_rms)
            ax[0].set_ylabel('ECG_{RMS}')
            ax[1].plot(ecg_grad)
            ax[1].set_ylabel('ECG Sec Der')
            ax[0].axvline(qrs_start, color='k', linestyle='--')
            ax[1].axvline(qrs_start, color='k', linestyle='--')

    return qrs_starts
