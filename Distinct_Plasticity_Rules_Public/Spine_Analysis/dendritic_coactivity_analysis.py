import numpy as np

from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.spine_utilities import (
    find_present_spines,
)

from Distinct_Synaptic_Plasticity_Rules.Utilities import activity_timestamps as t_stamps
from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.coactivity_functions import (
    calculate_coactivity,
    calculate_weighted_coactivity,
    calculate_fraction_coactive,
    get_conservative_coactive_binary,
)
from Distinct_Synaptic_Plasticity_Rules.Utilities.mean_trace_functions import (
    analyze_event_activity,
)
from Distinct_Synaptic_Plasticity_Rules.Utilities import data_utilities as d_utils


def dendritic_coactivity_analysis(
    spine_activity,
    spine_dFoF,
    dendrite_activity,
    dendrite_dFoF,
    spine_flags,
    activity_window=(-2, 4),
    sampling_rate=60,
    iterations=1000,
):
    """Function to analyze spine-dendrite coincident activity

    INPUT PARAMETERS
        spine_activity - 2d np.array of the binarized spine activity traces.
                        Each column represents a spine

        spine_dFoF - 2d np.array of the GluSnFr dFoF traces for each spine

        dendrite_activity - 2d np.array of the binarized dendrite activity traces
                            Each column is the activity of the partent dendrite
                            for each spine

        dendrite_dFoF - 2d np.array of the dendrite calcium dFoF

        spine_flags - list of the spine flags

        activity_window - tuple specifying the activity window in sec to analyze

        sampling_rate - int specifying the imaging sampling rate

        iterations - int specifying how many shuffles to estimate chance

    OUTPUT PARAMETERS
        dendrite_coactivity_rate - 1d np.array of the coincident activity
                                    rates for each spine

        dendrite_coactivity_rate_norm - 1d np.array of the normalized coincident
                                        activity rates for each spine

        dendrite_coactivity_matrix - 2d np.array of the binarized coactivity
                                    events for each spine (time x spine)

        spine_fraction_coactive - 1d np.array of the fraction of spine events
                                  that are coactive with the dendrite

        relative_onsets - 1d np.array of the spine activity onsets relative
                         dendrite event onset during coincident events

        spine_coactive_traces - list of 2d np.arrays of each spines activity
                                during each coincident event (time x event)

        dendrite_coactive_traces - list of 2d np.arrays of each dendrites
                                    activity during each coincident event

        coactive_event_num - np.array of the number of coincident events
                            for each spine

    """
    # Get present spine idxs
    present_spines = find_present_spines(spine_flags)

    # Set up some outputs
    dendrite_coactivity_matrix = np.zeros(spine_activity.shape)
    dendrite_noncoactivity_matrix = np.zeros(spine_activity.shape)
    dendrite_coactivity_rate = np.zeros(spine_activity.shape[1])
    dendrite_coactivity_rate_norm = np.zeros(spine_activity.shape[1])
    weighted_dendrite_coactivity_rate = np.zeros(spine_activity.shape[1])
    weighted_dendrite_coactivity_rate_norm = np.zeros(spine_activity.shape[1])
    spine_fraction_coactive = np.zeros(spine_activity.shape[1])
    coactive_event_num = np.zeros(spine_activity.shape[1])

    ## Temp variable
    dend_onsets = [[] for i in range(spine_activity.shape[1])]

    # Iterate through each spine the calculate coactivity
    for spine in range(spine_activity.shape[1]):
        # Skip absent spines
        if present_spines[spine] == False:
            continue

        s_activity = spine_activity[:, spine]
        s_dFoF = spine_dFoF[:, spine]
        d_activity = dendrite_activity[:, spine]
        d_dFoF = dendrite_dFoF[:, spine]

        ## Calculate coactivity rate
        coactivity_rate = calculate_coactivity(s_activity, d_activity, sampling_rate)
        weighted_coactivity_rate = calculate_weighted_coactivity(
            s_activity, s_dFoF, d_activity, d_dFoF, sampling_rate
        )

        ## Estimate chance coactivity rate
        shuffled_rates = []
        shuffled_weighted_rates = []
        for _ in range(iterations):
            if (np.nansum(s_activity) == 0) or (np.nansum(d_activity) == 0):
                shuffled_rates.append(0)
                continue
            s_shuff = d_utils.shuffle_binary_chunks(s_activity)
            d_shuff = d_utils.shuffle_binary_chunks(d_activity)
            shuff_rate = calculate_coactivity(s_shuff, d_shuff, sampling_rate)
            shuffled_rates.append(shuff_rate)

            ws_shuff, ws_shuff_d = d_utils.shuffle_binary_chunks_paired(
                s_activity, s_dFoF
            )
            wd_shuff, wd_shuff_d = d_utils.shuffle_binary_chunks_paired(
                d_activity, d_dFoF
            )
            shuff_weight_rate = calculate_weighted_coactivity(
                ws_shuff, ws_shuff_d, wd_shuff, wd_shuff_d, sampling_rate
            )
            shuffled_weighted_rates.append(shuff_weight_rate)

        # Get the median of the shuffled rates
        chance_rate = np.nanmedian(shuffled_rates)
        weighted_chance_rate = np.nanmedian(shuffled_weighted_rates)

        # Normalize coactivity rate
        coactivity_rate_norm = coactivity_rate - chance_rate
        weighted_coactivity_rate_norm = weighted_coactivity_rate - weighted_chance_rate

        # Get fraction coactive and coactivity trace
        frac_coactive, coactivity = calculate_fraction_coactive(s_activity, d_activity)

        # Get non coincident trace
        _, noncoactivity = get_conservative_coactive_binary(s_activity, d_activity)

        # Store the values
        dendrite_coactivity_rate[spine] = coactivity_rate
        dendrite_coactivity_rate_norm[spine] = coactivity_rate_norm
        weighted_dendrite_coactivity_rate[spine] = weighted_coactivity_rate
        weighted_dendrite_coactivity_rate_norm[spine] = weighted_coactivity_rate_norm
        spine_fraction_coactive[spine] = frac_coactive
        # dendrite_coactivity_matrix[:, spine] = coactivity
        dendrite_noncoactivity_matrix[:, spine] = noncoactivity

        # Get binary trace of coactive dendritic events
        dend_coactive, _ = get_conservative_coactive_binary(d_activity, coactivity)
        dendrite_coactivity_matrix[:, spine] = dend_coactive
        # Get onsets of each event
        d_onsets = t_stamps.get_activity_timestamps(dend_coactive)
        # Only need the onsets
        d_onsets = [x[0] for x in d_onsets]
        # Refine the onsets
        if len(d_onsets) == 0:
            dend_onsets[spine] = d_onsets
        else:
            refine_d_onsets = t_stamps.refine_activity_timestamps(
                d_onsets,
                window=activity_window,
                max_len=len(d_activity),
                sampling_rate=sampling_rate,
            )
            dend_onsets[spine] = refine_d_onsets
        # Calculate the number of coactive evnets
        coactive_event_num[spine] = len(d_onsets)

    # Analyze the activity during coactive events
    ## Dendrite dFoF
    (
        dendrite_coactive_traces,
        _,
        _,
    ) = analyze_event_activity(
        dendrite_dFoF,
        dend_onsets,
        activity_window=activity_window,
        center_onset=True,
        smooth=True,
        avg_window=None,
        sampling_rate=sampling_rate,
    )

    ## Spine dFoF
    (
        spine_coactive_traces,
        _,
        spine_onsets,
    ) = analyze_event_activity(
        spine_dFoF,
        dend_onsets,
        activity_window=activity_window,
        center_onset=False,
        smooth=True,
        avg_window=None,
        sampling_rate=sampling_rate,
    )

    # Get the relative onset
    ## center point of trace is dendrite onset
    ### Find center point index
    center_point = int(np.absolute(activity_window[0] * sampling_rate))

    relative_onsets = np.zeros(spine_activity.shape[1]) * np.nan
    ## Calulate relative onset for each spine
    for i, onset in enumerate(spine_onsets):
        try:
            rel_onset = (int(onset) - center_point) / sampling_rate
        except ValueError:
            rel_onset = np.nan
        relative_onsets[i] = rel_onset

    return (
        dendrite_coactivity_rate,
        weighted_dendrite_coactivity_rate,
        dendrite_coactivity_rate_norm,
        weighted_dendrite_coactivity_rate_norm,
        dendrite_coactivity_matrix,
        dendrite_noncoactivity_matrix,
        spine_fraction_coactive,
        relative_onsets,
        spine_coactive_traces,
        dendrite_coactive_traces,
        coactive_event_num,
    )
