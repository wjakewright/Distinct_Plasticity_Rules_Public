import numpy as np

from Distinct_Synaptic_Plasticity_Rules.Utilities import data_utilities as d_utils
from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.spine_utilities import (
    bin_by_position,
    find_present_spines,
)
from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.coactivity_functions import (
    calculate_coactivity_correlations,
)


def calculate_distance_coactivity_correlations(
    spine_activity,
    spine_dFoF,
    spine_positions,
    spine_flags,
    spine_groupings,
    bin_size=5,
):
    """Function to calculate the signal correlations between spines
    along the same dendrites

    INPUT PARAMETERS
        spine_activity - np.array of the binarized spine activity traces
                Each column represents a spine

        spine_dFoF - np.array of the spine dFoF traces
                     Each column represents a spine

        spine_positions - np.array of t he corresponding spine positions
                        along the dendrite for each spine

        flags - list of the spine flags

        spine_groupings - list with the corresponding groupings of the spines
                        on the same dendrite

        bin_size - int or float specifying the distance to bin over

        cluster_dist - int specifying the distance to be considered local

        iterations - int specifying how many times to shuffle to estimate chance

        sampling_rate - int specifying the imaging sampling rate

    OUTPUT PARAMETERS
        distance_signal_correlation_solo - 2d np.array of the solo signal correlation
                                             for each spine (column) over the binned distances (rows)

        distance_signal_correlation_paired - 2d np.array of the paired signal correlation
                                             for each spine (column) over the binned distances (rows)


    """
    # Set up the positions bins
    MAX_DIST = 40
    bin_num = int(MAX_DIST / bin_size)
    position_bins = np.linspace(0, MAX_DIST, bin_num + 1)

    # Set up the output variables
    distance_signal_correlation_solo = (
        np.zeros((bin_num, spine_activity.shape[1])) * np.nan
    )
    distance_signal_correlation_paired = (
        np.zeros((bin_num, spine_activity.shape[1])) * np.nan
    )

    # Find the present spines
    present_spines = find_present_spines(spine_flags)

    # Iterate through each dendrite grouping
    for spines in spine_groupings:
        s_activity = spine_activity[:, spines]
        s_dFoF = spine_dFoF[:, spines]
        positions = spine_positions[spines]
        curr_present = present_spines[spines]

        # Iterate through each dendrite grouping
        for spine in range(s_activity.shape[1]):
            curr_solo_corr = []
            curr_paired_corr = []
            curr_spine_activity = s_activity[:, spine]
            curr_spine_dFoF = s_dFoF[:, spine]
            # Calcualte the correlations with each other spine
            for partner in range(s_activity.shape[1]):
                # Don't compare spines to themselves
                if partner == spine:
                    continue
                # Don't compare with eliminated or absent spines
                if curr_present[spine] == False:
                    curr_solo_corr.append(np.nan)
                    curr_paired_corr.append(np.nan)
                    continue
                if curr_present[partner] == False:
                    curr_solo_corr.append(np.nan)
                    curr_paired_corr.append(np.nan)
                # Get partner activity
                partner_activity = s_activity[:, partner]
                partner_dFoF = s_dFoF[:, partner]

                solo, paired = calculate_coactivity_correlations(
                    curr_spine_activity,
                    partner_activity,
                    curr_spine_dFoF,
                    partner_dFoF,
                )
                curr_solo_corr.append(solo)
                curr_paired_corr.append(paired)

            # Sort correlations by positions
            ## Get position of current target spine
            curr_pos = positions[spine]
            ## Get positions of all other spines
            pos = [x for idx, x in enumerate(positions) if idx != spine]
            # Normalize the distances relative to target spine
            relative_pos = np.array(pos) - curr_pos
            relative_pos = np.absolute(relative_pos)
            # Sort coactivity and positions based on distance
            sorted_solo_correlations = np.array(
                [x for _, x in sorted(zip(relative_pos, curr_solo_corr))]
            )
            sorted_paired_correlatins = np.array(
                [x for _, x in sorted(zip(relative_pos, curr_paired_corr))]
            )
            sorted_positions = np.array(
                [y for y, _ in sorted(zip(relative_pos, curr_solo_corr))]
            )
            # Bin the data
            binned_solo = bin_by_position(
                sorted_solo_correlations,
                sorted_positions,
                position_bins,
            )
            binned_paired = bin_by_position(
                sorted_paired_correlatins,
                sorted_positions,
                position_bins,
            )

            distance_signal_correlation_solo[:, spines[spine]] = binned_solo
            distance_signal_correlation_paired[:, spines[spine]] = binned_paired

    return distance_signal_correlation_solo, distance_signal_correlation_paired
