import numpy as np

import scipy.signal as sysignal
import scipy as sy
from sklearn.preprocessing import MinMaxScaler

from Distinct_Synaptic_Plasticity_Rules.Utilities import data_utilities as d_utils
from Distinct_Synaptic_Plasticity_Rules.Utilities.activity_timestamps import (
    get_activity_timestamps,
    refine_activity_timestamps,
)


def calculate_SNR(activity, dFoF):
    """Function to calculate the SNR of dFoF measurements

    INPUT PARAMETERS
        activity - 2d np.ndarray of binarized activity for all
                    ROIs in a dataset (time x ROI)

        dFoF - 2d np.ndarray of dFoF traces for all ROIs
                in a dataset (time x ROI)

    OUTPUT PARAMETERS
        signal_to_noise - 1d np.ndarray of the estimated SNR for each ROI

    """
    # calulate event amplitudes first
    avg_amplitudes, taus, traces, scaled_traces = calculate_event_amplitude(
        activity, dFoF, 60
    )
    # Setup the output
    signal_to_noise = np.zeros(activity.shape[1]) * np.nan
    noise_estimate = np.zeros(activity.shape[1]) * np.nan

    # Go through each ROI seperately
    for i in range(activity.shape[1]):
        curr_activity = activity[:, i]
        curr_dFoF = dFoF[:, i]
        # Skip ROIs with no events
        if not np.nansum(curr_activity):
            continue

        # Find active and inactive indexes
        active_idxs = np.nonzero(curr_activity == 1)[0]
        inactive_idxs = np.nonzero(curr_activity == 0)[0]

        # Find max signal during events
        # signal = np.nanmax(curr_dFoF[active_idxs])
        signal = avg_amplitudes[i]

        # Estimate noise from inactive periods
        inactive_trace = curr_dFoF[inactive_idxs]
        below_zero = inactive_trace[inactive_trace < 0]
        noise_est = np.nanstd(np.concatenate((below_zero, -below_zero)))
        noise_est = np.nanstd(curr_dFoF)

        # Calculate SNR
        snr = (signal) / (noise_est)
        signal_to_noise[i] = snr
        noise_estimate[i] = noise_est

    return signal_to_noise, avg_amplitudes, noise_estimate, taus, traces, scaled_traces


def calculate_event_amplitude(activity, dFoF, sampling_rate=60):
    """Function to calculate the average event ROIs"""
    DISTANCE = 0.5 * sampling_rate

    # Setup the output\
    avg_amplitude = np.zeros(activity.shape[1]) * np.nan
    avg_taus = np.zeros(activity.shape[1]) * np.nan
    mean_traces = [None for _ in range(activity.shape[1])]
    scaled_traces = [None for _ in range(activity.shape[1])]

    # Go through each ROI
    for i in range(activity.shape[1]):
        curr_activity = activity[:, i]
        curr_dFoF = dFoF[:, i]
        # Skip if no activity
        if not np.nansum(curr_activity):
            continue

        # Find event onsets
        onsets = get_activity_timestamps(curr_activity)
        onsets = [x[0] for x in onsets]
        onsets = refine_activity_timestamps(onsets, (-1, 4), len(activity), 60)

        # Get dFoF around onsets
        traces, mean_trace = d_utils.get_trace_mean_sem(
            curr_dFoF.reshape(-1, 1),
            ["Spine"],
            onsets,
            window=(-1, 4),
            sampling_rate=sampling_rate,
        )
        traces = traces["Spine"]
        mean_trace = mean_trace["Spine"][0]

        # Initialize temp variable
        amps = np.zeros(traces.shape[1]) * np.nan
        taus = np.zeros(traces.shape[1]) * np.nan

        # Find amplitude of each event
        for event in range(traces.shape[1]):
            t = traces[:, event]
            t_smooth = sysignal.savgol_filter(t, 15, 3)

            med = np.nanmedian(t)
            std = np.nanstd(t)
            height = med + std
            peaks, props = sysignal.find_peaks(t, height=height, distance=DISTANCE)
            event_amps = props["peak_heights"]

            # Get the max peak
            try:
                max_amp = np.max(event_amps)
                max_peak = peaks[np.argmax(event_amps)]
            except ValueError:
                # Skip if no discernable peak
                continue

            decay_trace = t_smooth[max_peak:]
            try:
                d_half_max = np.nonzero(decay_trace < 0.5 * max_amp)[0][0]
            except IndexError:
                d_half_max = len(decay_trace)

            amps[event] = max_amp
            taus[event] = d_half_max

        avg_amplitude[i] = np.nanmean(amps)
        avg_taus[i] = np.nanmean(taus)

        scaler = MinMaxScaler()
        scaled_trace = scaler.fit_transform(mean_trace.reshape(-1, 1))

        mean_traces[i] = mean_trace
        scaled_traces[i] = scaled_trace

    return avg_amplitude, avg_taus, mean_traces, scaled_traces
