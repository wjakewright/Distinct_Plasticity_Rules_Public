import numpy as np

from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.spine_utilities import (
    find_present_spines,
    find_nearby_spines,
)
from Distinct_Synaptic_Plasticity_Rules.Utilities import activity_timestamps as t_stamps
from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.coactivity_functions import (
    calculate_fraction_coactive,
    get_conservative_coactive_binary,
)


def local_coactivity_properties(
    spine_activity, spine_flags, spine_positions, spine_groupings, cluster_dist=10
):
    """Function to get some properties related to local coactivity

    INPUT PARAMETERS
        spine_activity- 2d np.array of the binarized spine activity traces
                        Each column represents a spine

        spine_flags - list of the spine flags

        spine_positions - np.array of the corresponding spine positions along the dendrite

        spine_groupings - list of the groupings of spines on the same dendrites

        cluster_dist - int or float specifying the distance (um) that is considered local

    OUTPUT PARAMETERS
        fraction_coactive - np.array of the fraction of activity that is coactive for each spine

        avg_coactive_spine_num -  np.array of the num of spines coactive with each spine

        coactivity_matrix - 2d array of the binarize coactivity for each spine

    """
    # Get the nearby spine idxs for each spine
    nearby_spine_idxs = find_nearby_spines(
        spine_positions, spine_flags, spine_groupings, None, cluster_dist
    )

    # Also find present spines
    present_spines = find_present_spines(spine_flags)

    # Set up the outputs
    fraction_coactive = np.zeros(spine_activity.shape[1])
    avg_coactive_spine_num = np.zeros(spine_activity.shape[1])
    coactivity_matrix = np.zeros(spine_activity.shape)
    noncoactivity_matrix = np.zeros(spine_activity.shape)

    # Iterate through each spine
    for spine in range(spine_activity.shape[1]):
        # Skip if spine is not present
        if present_spines[spine] == False:
            continue
        # Generate a combined nearby activity trace
        ## Make combined activity zero if there are no nearby spine
        if (nearby_spine_idxs[spine] is None) or (len(nearby_spine_idxs[spine]) == 0):
            combined_nearby_activity = np.zeros(spine_activity.shape[0])
        else:
            nearby_spine_activity = spine_activity[:, nearby_spine_idxs[spine]]
            combined_nearby_activity = np.nansum(nearby_spine_activity, axis=1)
            # Constrain max value to 1
            combined_nearby_activity[combined_nearby_activity > 1] = 1

        # Calculate fraction locally coactive
        frac_coactive, coactive_trace = calculate_fraction_coactive(
            spine_activity[:, spine], combined_nearby_activity
        )
        ## Also get a non-coactive trace
        # combined_nearby_inactivity = 1 - combined_nearby_activity
        _, noncoactive_trace = get_conservative_coactive_binary(
            spine_activity[:, spine], combined_nearby_activity
        )
        # _, noncoactive_trace = calculate_fraction_coactive(
        #    spine_activity[:, spine], combined_nearby_inactivity
        # )

        # Store values
        fraction_coactive[spine] = frac_coactive
        coactivity_matrix[:, spine] = coactive_trace
        noncoactivity_matrix[:, spine] = noncoactive_trace

        # Find how many nearby spines are active during each event
        nearby_activity = spine_activity[:, nearby_spine_idxs[spine]]
        ## Reshape if only one nearby spine
        if len(nearby_activity.shape) == 1:
            nearby_activity = nearby_activity.reshape(-1, 1)

        # Get onsets of each local event
        ## Skip if no coactivity
        if not np.nansum(coactive_trace):
            continue

        timestamps = t_stamps.get_activity_timestamps(coactive_trace)
        if len(timestamps) == 0:
            continue

        num_coactive = []
        # Iterate through each event
        for event in timestamps:
            active_count = 0
            for nearby in range(nearby_activity.shape[1]):
                event_activity = nearby_activity[:, nearby][event[0] : event[1]]
                if np.nansum(event_activity):
                    active_count = active_count + 1
            num_coactive.append(active_count)

        # Average the number of coactive spines across events
        avg_num = np.nanmean(num_coactive)
        avg_coactive_spine_num[spine] = avg_num

    return (
        fraction_coactive,
        avg_coactive_spine_num,
        coactivity_matrix,
        noncoactivity_matrix,
    )
