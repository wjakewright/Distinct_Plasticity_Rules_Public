import numpy as np

from Distinct_Synaptic_Plasticity_Rules.Utilities import data_utilities as d_utils
from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.spine_utilities import (
    bin_by_position,
    find_present_spines,
)
from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.coactivity_functions import (
    calculate_weighted_coactivity,
)


def calculate_distance_weighted_coactivity(
    spine_activity,
    spine_dFoF,
    spine_positions,
    spine_flags,
    spine_groupings,
    bin_size=5,
    cluster_dist=10,
    iterations=5000,
    sampling_rate=60,
):
    """Function to calculate pairwise coactivity rates between spines
    along the same dendrite

    INPUT PARAMETERS
        spine_activity - np.array of the binarized spine activity traces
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
        binned_coactivity - 2d np.array of the coactivity for each spine (column)
                            over the binned distances (rows)

        binned_coactivity_norm - 2d np.array of the normalized coactivity of each
                                 spine (column) over the binned distances (row)

        avg_local_coactivity - 1d np.array of the average local coactivity determined
                                by cluster size

        avg_local_coactivity_norm - 1d np.array of the average local norm coactivity determined
                                    by cluster size

        position_bins - np.array of the distances the data were binned over

    """
    # Set up the positions bins
    MAX_DIST = 40
    bin_num = int(MAX_DIST / bin_size)
    position_bins = np.linspace(0, MAX_DIST, bin_num + 1)

    cluster_num = int(MAX_DIST / cluster_dist)
    cluster_bins = np.linspace(0, MAX_DIST, cluster_num + 1)

    # Set up the output variables
    binned_coactivity = np.zeros((bin_num, spine_activity.shape[1])) * np.nan
    binned_coactivity_norm = np.zeros((bin_num, spine_activity.shape[1])) * np.nan
    avg_local_coactivity = np.zeros(spine_activity.shape[1]) * np.nan
    avg_local_coactivity_norm = np.zeros(spine_activity.shape[1]) * np.nan

    # Find the present spines
    present_spines = find_present_spines(spine_flags)

    # Iterate through each dendrite grouping
    for spines in spine_groupings:
        s_activity = spine_activity[:, spines]
        s_dFoF = spine_dFoF[:, spines]
        positions = spine_positions[spines]
        curr_present = present_spines[spines]

        # Iterate through each spine on this dendrite
        for spine in range(s_activity.shape[1]):
            curr_coactivity = []
            curr_coactivity_norm = []
            curr_spine = s_activity[:, spine]
            curr_dFoF = s_dFoF[:, spine]
            # Calculate coactivity with each other spine
            for partner in range(s_activity.shape[1]):
                # Don't compare spines to themselves
                if partner == spine:
                    continue
                # Don't compare eliminated and absent spines
                if curr_present[spine] == False:
                    curr_coactivity.append(np.nan)
                    curr_coactivity_norm.append(np.nan)
                    continue
                if curr_present[partner] == False:
                    curr_coactivity.append(np.nan)
                    curr_coactivity_norm.append(np.nan)
                    continue
                # Get partner activity
                partner_spine = s_activity[:, partner]
                partner_dFoF = s_dFoF[:, partner]
                # Calculate the real coactivity
                co_rate = calculate_weighted_coactivity(
                    curr_spine,
                    curr_dFoF,
                    partner_spine,
                    partner_dFoF,
                    sampling_rate=sampling_rate,
                )
                # Estimate chance coactivity
                shuffled_rates = []
                for _ in range(iterations):
                    if (np.nansum(curr_spine) == 0) or (np.nansum(partner_spine) == 0):
                        shuffled_rates.append(0)
                        continue
                    curr_shuff, curr_shuff_d = d_utils.shuffle_binary_chunks_paired(
                        curr_spine, curr_dFoF
                    )
                    partner_shuff, partner_shuff_d = (
                        d_utils.shuffle_binary_chunks_paired(
                            partner_spine, partner_dFoF
                        )
                    )
                    shuff_rate = calculate_weighted_coactivity(
                        curr_shuff,
                        curr_shuff_d,
                        partner_shuff,
                        partner_shuff_d,
                        sampling_rate=sampling_rate,
                    )
                    shuffled_rates.append(shuff_rate)

                # Get median as chance estimation
                chance_rate = np.nanmedian(shuffled_rates)
                # Normalize coactivity rate
                norm_rate = co_rate - chance_rate

                curr_coactivity.append(co_rate)
                curr_coactivity_norm.append(norm_rate)

            # Order rates by positions
            curr_pos = positions[spine]
            pos = [x for idx, x in enumerate(positions) if idx != spine]
            # Normalize distances relative to current spine positions
            relative_pos = np.array(pos) - curr_pos
            relative_pos = np.absolute(relative_pos)
            # Sort coactivity and positions based on distance
            sorted_coactivity = np.array(
                [x for _, x in sorted(zip(relative_pos, curr_coactivity))]
            )
            sorted_coactivity_norm = np.array(
                [x for _, x in sorted(zip(relative_pos, curr_coactivity_norm))]
            )
            sorted_positions = np.array(
                [y for y, _ in sorted(zip(relative_pos, curr_coactivity))]
            )
            # Bin the data
            binned_co = bin_by_position(
                sorted_coactivity, sorted_positions, position_bins
            )
            binned_co_norm = bin_by_position(
                sorted_coactivity_norm, sorted_positions, position_bins
            )
            binned_coactivity[:, spines[spine]] = binned_co
            binned_coactivity_norm[:, spines[spine]] = binned_co_norm

            # get local coactivity
            local_co = bin_by_position(
                sorted_coactivity, sorted_positions, cluster_bins
            )
            local_co_norm = bin_by_position(
                sorted_coactivity_norm,
                sorted_positions,
                cluster_bins,
            )
            avg_local_coactivity[spines[spine]] = local_co[0]
            avg_local_coactivity_norm[spines[spine]] = local_co_norm[0]

    return (
        binned_coactivity,
        binned_coactivity_norm,
        avg_local_coactivity,
        avg_local_coactivity_norm,
        position_bins,
    )
