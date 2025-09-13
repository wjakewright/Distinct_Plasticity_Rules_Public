from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.calculate_distance_coactivity_rate import (
    calculate_distance_coactivity_rate,
)

from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.spine_utilities import (
    calculate_nearby_vs_distance_variable,
)


def distance_coactivity_rate_analysis(
    spine_activity,
    spine_positions,
    spine_flags,
    spine_groupings,
    bin_size=5,
    cluster_dist=10,
    iterations=1000,
    sampling_rate=60,
):
    """Function to coordinate calculating the pairwise coactivity between spines
    along the same dendrites

    INPUT PARAMETERS
         spine_activity - 2d array of binarized spine activity (time x spine)

         spine_positions - 1d array of the spines positions along the dendrites

         spine_flags - list of the spine flags

         spine_groupings - list of the grouping of spines on the different dendrites
                             within the same FOV dataset

         bin_size - int specifying the distance to bin spines over

         cluster_dist - int specifying what is considered local

         iterations - int specifying how many shuffles to perform to
                      estimate chance coactivity levels

         sampling_rate - int specifying the imaging sampling rate

     OUTPUT PARAMETERS
        distance_coactivity_rate - 2d array of the binned coactivity rates for each spine
                                    (distance bin x spine)

        distance_coactivity_rate_norm - 2d array of the binned normalized coactivity rates for
                                        each spine (distance bin x spine)

        avg_local_coactivity - 1d np.array of the average local coactivity determined
                                by cluster size

        avg_local_coactivity_norm - 1d np.array of the average local norm coactivity determined
                                    by cluster size

        relative_local_coactivity - 1d np.array of the relative difference between coactivity at local
                                     and distant bins

        relative_local_coactivity_norm - 1d np.array of the relative differences between norm coactivity
                                        at local and distant bins

        position_bins - 1d array of the distance bins

    """

    # Calculate the distance dependent coactivity rates
    (
        distance_coactivity_rate,
        distance_coactivity_rate_norm,
        avg_local_coactivity,
        avg_local_coactivity_norm,
        position_bins,
    ) = calculate_distance_coactivity_rate(
        spine_activity,
        spine_positions,
        spine_flags,
        spine_groupings,
        bin_size,
        cluster_dist,
        iterations,
        sampling_rate,
    )

    # Caluclate the relative local coactivity rate
    relative_local_coactivity = calculate_nearby_vs_distance_variable(
        distance_coactivity_rate,
        position_bins,
        cluster_dist,
    )
    relative_local_coactivity_norm = calculate_nearby_vs_distance_variable(
        distance_coactivity_rate_norm,
        position_bins,
        cluster_dist,
    )

    return (
        distance_coactivity_rate,
        distance_coactivity_rate_norm,
        avg_local_coactivity,
        avg_local_coactivity_norm,
        relative_local_coactivity,
        relative_local_coactivity_norm,
        position_bins,
    )
