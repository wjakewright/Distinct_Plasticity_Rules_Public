import numpy as np
from scipy import stats

from Distinct_Synaptic_Plasticity_Rules.Utilities.activity_timestamps import (
    get_activity_timestamps,
    refine_activity_timestamps,
)


def calculate_coactivity(trace_1, trace_2, sampling_rate=60):
    """Function to calculate the coactivity between two binarized traces

    INPUT PARAMETERS
        trace_1 - 1d np.ndarray of the binarized activity trace of the first ROI

        trace_2 - 1d np.ndarray of the binarized activity trace of the second ROI

        sampling_rate - int specifying the imaging rate

    OUTPUT PARAMETERS
        coactivity_rate - float of the coactivity rate between two traces per min

    """
    # Calculate the duration of the period being compared
    duration = len(trace_1) / sampling_rate
    # Enforce duration is a float
    duration = float(duration)

    # Check if traces dispaly activity
    if (np.nansum(trace_1) == 0) or (np.nansum(trace_2) == 0):
        return 0

    # Check if traces are active at the very beginning
    ## If so, force first value to be 0
    if trace_1[0] == 1:
        trace_1[0] = 0
    if trace_2[0] == 1:
        trace_2[0] = 0

    # Generate a coactivity trace
    coactivity = trace_1 * trace_2

    # Skip if no coactivity
    if not np.nansum(coactivity):
        return 0

    # Find the onsets of coactivity
    coactive_events = np.nonzero(np.diff(coactivity) == 1)[0]
    coactive_event_num = len(coactive_events)

    # Calulate coactivity rate
    coactivity_rate = coactive_event_num / duration
    ## Convert to miniute timescale
    coactivity_rate = coactivity_rate * 60

    return coactivity_rate


def calculate_fraction_coactive(trace_1, trace_2):
    """Function to determine the fraction of spine's activity
    that is coactive

    INPUT PARAMETERS
        trace_1 - 1d np.ndarray of the binarized activity trace of the first ROI

        trace_2 - 1d np.ndarray of the binarized activity trace of the second ROI

    OUTPUT PARAMETERS
        fraction_coactive - flaot of the fraction of trace_1 activity taht is coactive

        coactivity_trace - 1d binarized array of trace 1 activity that is coactive with
                            trace 2

    """
    # Check if traces display activity
    if (np.nansum(trace_1) == 0) or (np.nansum(trace_2) == 0):
        return (0, np.zeros(len(trace_1)))

    # Check if traces are active at the very beginning
    ## If so, force first value to be 0
    if trace_1[0] == 1:
        trace_1[0] = 0
    if trace_2[0] == 1:
        trace_2[0] = 0

    # Calulate fraction of activity that is coactive
    ## Get active periods of target trace
    trace_1_event_num = len(np.nonzero(np.diff(trace_1) == 1)[0])
    timestamps = get_activity_timestamps(trace_1)
    ## Compare active epochs to other trace
    coactive_idxs = []
    for t in timestamps:
        if np.nansum(trace_2[t[0] : t[1]]):
            coactive_idxs.append(t)
    ## Generate coactive trace
    coactivity_trace = np.zeros(len(trace_1))
    for epoch in coactive_idxs:
        coactivity_trace[epoch[0] : epoch[1]] = 1
    ## Calculate fractions
    fraction_coactive = len(coactive_idxs) / trace_1_event_num

    return fraction_coactive, coactivity_trace


def calculate_coactivity_correlations(
    activity_1,
    activity_2,
    dFoF_1,
    dFoF_2,
):
    """Function to perform signal correlations between spines
    during coactivity events

    INPUT PARAMETERS
        activity_1 - 1d np.array of first spine's binarized activity

        activity_2 - 1d np.array of second spine's binarized activity

        dFoF_1 - 1d np.array of the first spine's dFoF trace

        dFoF_2 - 1d np.array of the second spine's dFoF trace

    OUTPUT PARAMETERS
        solo_signal_correlation - float of the signal correlation when
                                    using only the first spines activity

        paired_signal_correlation - float of the signal correlation when
                                    both spines must be coactive

    """
    # Check if traces display activity
    if np.nansum(activity_1) == 0:
        return (0, 0)

    # Check if traces are active at the very beginning
    ## If so, force first value to be 0
    if activity_1[0] == 1:
        activity_1[0] = 0
    if activity_2[0] == 1:
        activity_2[0] = 0

    # Get coactivity trace
    _, coactivity = calculate_fraction_coactive(activity_1, activity_2)

    # First calculate the solo signal correlation
    ## Get event timestamps
    solo_events = get_activity_timestamps(activity_1)
    if len(solo_events) == 0:
        return (0, 0)

    solo_amps_1 = []
    solo_amps_2 = []
    for event in solo_events:
        # Get each rois dFoF during the event
        event_trace_1 = dFoF_1[event[0] : event[1]]
        event_trace_2 = dFoF_2[event[0] : event[1]]
        # measure their max amplitudes
        solo_amps_1.append(np.nanmax(event_trace_1))
        solo_amps_2.append(np.nanmax(event_trace_2))

    if (len(solo_amps_1) < 2) or (len(solo_amps_2) < 2):
        return (0, 0)

    ## Correlate the two amplitude arrays
    solo_signal_correlation = stats.pearsonr(solo_amps_1, solo_amps_2)[0]

    # Repeate for the paired events
    ## First check if there is coactivity between them
    if np.nansum(coactivity) == 0:
        return solo_signal_correlation, 0

    paired_events = get_activity_timestamps(coactivity)

    paired_amps_1 = []
    paired_amps_2 = []
    for event in paired_events:
        # Get each rois dFoF during the event
        event_trace_1 = dFoF_1[event[0] : event[1]]
        event_trace_2 = dFoF_2[event[0] : event[1]]
        # measure their max amplitudes
        paired_amps_1.append(np.nanmax(event_trace_1))
        paired_amps_2.append(np.nanmax(event_trace_2))

    ## Correlate the two amplitude arrays
    if len(paired_amps_1) > 1:
        paired_signal_correlation = stats.pearsonr(paired_amps_1, paired_amps_2)[0]
    else:
        paired_signal_correlation = np.nan

    return solo_signal_correlation, paired_signal_correlation


def get_conservative_coactive_binary(trace_1, trace_2):
    """Helper function to get a conservative binary coactivity trace
    by looking for periods where there is no overlap for each event"""

    timestamps = get_activity_timestamps(trace_1)
    # Get non overlapping idxs
    coactive_idxs = []
    noncoactive_idxs = []
    for t in timestamps:
        if np.nansum(trace_2[t[0] : t[1]]):
            coactive_idxs.append(t)
        else:
            noncoactive_idxs.append(t)
    # Generate the binary coactive trace
    coactivity_trace = np.zeros(len(trace_1))
    for epoch in coactive_idxs:
        coactivity_trace[epoch[0] : epoch[1]] = 1
    # Generate binary noncoactive trace
    noncoactivity_trace = np.zeros(len(trace_1))
    for epoch in noncoactive_idxs:
        noncoactivity_trace[epoch[0] : epoch[1]] = 1

    return coactivity_trace, noncoactivity_trace


def calculate_weighted_coactivity(
    trace_1,
    dFoF_1,
    trace_2,
    dFoF_2,
    sampling_rate=60,
):
    """Functon to calculate the weighted coactivity between two binarized traces"""

    # Calculate the duration of the period being compared
    duration = len(trace_1) / sampling_rate
    # Enforce duration is a float
    duration = float(duration)

    # Check if traces dispaly activity
    if (np.nansum(trace_1) == 0) or (np.nansum(trace_2) == 0):
        return 0

    # Check if traces are active at the very beginning
    ## If so, force first value to be 0
    if trace_1[0] == 1:
        trace_1[0] = 0
    if trace_2[0] == 1:
        trace_2[0] = 0

    # Generate a coactivity trace
    coactivity = trace_1 * trace_2

    if not np.nansum(coactivity):
        return 0

    # Get coactive periods
    coactive_events = get_activity_timestamps(coactivity)

    event_weights = []
    for event in coactive_events:
        try:
            trace_1_amp = np.nanmax(dFoF_1[event[0] : event[1]])
            trace_2_amp = np.nanmax(dFoF_2[event[0] : event[1]])
            event_weights.append(np.nanmean((trace_1_amp, trace_2_amp)))
        except ValueError:
            event_weights.append(0)

    weighted_coactivity = np.nansum(event_weights) / duration
    weighted_coactivity = weighted_coactivity * 60

    return weighted_coactivity
