import time
import os

import numpy as np

from Distinct_Synaptic_Plasticity_Rules.Utilities import data_utilities as d_utils
from Distinct_Synaptic_Plasticity_Rules.Utilities.event_properties import (
    calculate_SNR,
    calculate_event_amplitude,
)
from Distinct_Synaptic_Plasticity_Rules.Utilities.movement_related_activity import (
    movement_related_activity,
)
from Distinct_Synaptic_Plasticity_Rules.Utilities.quantify_movement_quality import (
    quantify_movement_quality,
    correlate_spine_dendrite_movements,
)
from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.spine_utilities import (
    load_spine_datasets,
    parse_movement_nonmovement_spines,
)
from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.distance_coactivity_rate_analysis import (
    distance_coactivity_rate_analysis,
)
from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.local_coactivity_properties import (
    local_coactivity_properties,
)
from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.calculate_distance_coactivity_correlations import (
    calculate_distance_coactivity_correlations,
)
from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.structural_plasticity import (
    calculate_volume_change,
    classify_plasticity,
)

from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.spatial_clustering import (
    spatial_clustering,
)

from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.variable_spatial_distribution import (
    variable_spatial_distribution,
)
from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.dendritic_coactivity_analysis import (
    dendritic_coactivity_analysis,
)
from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.calculate_distance_weighted_coactivity import (
    calculate_distance_weighted_coactivity,
)
from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.coactivity_functions import (
    get_conservative_coactive_binary,
)
from Distinct_Synaptic_Plasticity_Rules.Utilities.save_load_pickle import save_pickle
from Distinct_Synaptic_Plasticity_Rules.Utilities.join_analyzed_datasets import (
    join_analyzed_datasets,
)


def analyze_spine_activity(
    mouse_list,
    session,
    fov_type="apical",
    activity_window=(-2, 4),
    cluster_dist=10,
    save_ind=False,
    save_grouped=False,
):
    """Function to handle the main analyses of dual channel spine
    imaging data

    INPUT PARAMETERS
        mouse_list - list of str specifying the mice to analyze

        session - str specifying the session to analyse

        fov_type - str specifying whether to analyze apical or
                    basal FOVs

        activity_window - tuple specifying the window around which
                            activity events should be analyzed in seconds

        cluster_dist - int specifying the distance between spines that
                        is to be considered "local"

        save_ind - boolean specifying whether to save data for individual mice

        save_grouped - boolean specifying whether to save the data grouped
                        across all mice

    """
    # Constants
    THRESH = (0.25, 0.5)  # Plasticity thresholds

    # Analyze each mouse seperately
    dendrite_tracker = 0
    analyzed_data_list = []

    for mouse in mouse_list:
        print("________________________________________")
        print(f"- Analyzing {mouse}")
        # Load the data
        datasets = load_spine_datasets(mouse, [session], fov_type)

        # Analyze each FOV seperately
        for FOV, dataset in datasets.items():
            print(f"--- {FOV}")
            data = dataset[session]

            # Pull the relevant data
            sampling_rate = int(data["imaging_parameters"]["Sampling Rate"])
            zoom_factor = data["imaging_parameters"]["Zoom"]

            # Spine identifiers
            spine_groupings = data["spine_groupings"]
            spine_flags = data["spine_flags"]
            spine_positions = data["spine_positions"]
            dendrite_ids = data["dendrite_ids"]
            ## Follwoup session info
            followup_groupings = data["followup_groupings"]
            followup_flags = data["followup_flags"]
            followup_positions = data["followup_positions"]
            dendrite_branch_order = data["dendrite_branch_order"]

            # Raw spine volumes
            raw_spine_volume = data["corrected_spine_volume"]
            raw_followup_volume = data["corrected_followup_volume"]

            # Spine Activity
            spine_activity = data["spine_GluSnFr_activity"]
            spine_dFoF = data["spine_GluSnFr_processed_dFoF"]
            spine_floored = data["spine_GluSnFr_floored"]

            # Dendrite Activity
            dendrite_activity = data["dendrite_calcium_activity"]
            dendrite_dFoF = data["dendrite_calcium_processed_dFoF"]
            dendrite_floored = data["dendrite_calcium_floored"]

            # Movement-related information
            movement_spines = np.array(data["movement_spines"])
            rwd_movement_spines = np.array(data["reward_movement_spines"])
            nonmovement_spines, _ = parse_movement_nonmovement_spines(
                movement_spines, rwd_movement_spines
            )

            movement_dendrites = np.array(data["movement_dendrites"])
            rwd_movement_dendrites = np.array(data["reward_movement_dendrites"])
            nonmovement_dendrites, _ = parse_movement_nonmovement_spines(
                movement_dendrites, rwd_movement_dendrites
            )

            # Get unique dendrite identifier
            dendrite_number = np.zeros(spine_activity.shape[1]) * np.nan
            for grouping in spine_groupings:
                dendrite_number[grouping] = dendrite_tracker
                dendrite_tracker = dendrite_tracker + 1

            # Behavioral data
            lever_active = data["lever_active"]
            lever_force = data["lever_force_smooth"]
            lever_active_rwd = data["rewarded_movement_binary"]

            # Normalize volume measurements based on digital zoom
            ## Convert into an estimation of spine area in um
            pix_to_um = zoom_factor / 2
            spine_volumes = (np.sqrt(raw_spine_volume) / pix_to_um) ** 2
            followup_volumes = (np.sqrt(raw_followup_volume) / pix_to_um) ** 2

            # Perform spine-centric analyses
            print(f"---- Calculating event rate and SNR")
            rate_time = time.process_time()

            # Calculate activity event frequencies
            spine_activity_rate = d_utils.calculate_activity_event_rate(
                spine_activity, sampling_rate=sampling_rate
            )
            dendrite_activity_rate = d_utils.calculate_activity_event_rate(
                dendrite_activity, sampling_rate=sampling_rate
            )

            # Calculate the signal-to-noise ratio for each spine
            spine_SNR, spine_event_amp, spine_noise = calculate_SNR(
                spine_activity, spine_dFoF
            )
            dendrite_SNR, dend_event_amp, dendrite_noise = calculate_SNR(
                dendrite_activity, dendrite_dFoF
            )

            print(f"------ Complete {time.process_time() - rate_time} seconds")

            # Analyze activity during movements
            ## Get spine activity during movements
            print(f"---- Quantifying movement quality")
            mvmt_time = time.process_time()
            (
                spine_movement_traces,
                spine_movement_amplitudes,
                spine_movement_onsets,
            ) = movement_related_activity(
                lever_active=lever_active,
                activity=spine_activity,
                dFoF=spine_dFoF,
                smooth=True,
                avg_window=None,
                sampling_rate=sampling_rate,
                activity_window=activity_window,
            )
            ## Get dendrite activity during movements
            (
                dendrite_movement_traces,
                dendrite_movement_amplitudes,
                dendrite_movement_onsets,
            ) = movement_related_activity(
                lever_active=lever_active,
                activity=dendrite_activity,
                dFoF=dendrite_dFoF,
                smooth=True,
                avg_window=None,
                sampling_rate=sampling_rate,
                activity_window=activity_window,
            )

            # Assess movement encoding properties
            (
                spine_movements,
                spine_LMP_correlation,
                spine_movement_reliability,
                spine_movement_specificity,
                LMP,
            ) = quantify_movement_quality(
                mouse,
                spine_activity,
                lever_active,
                lever_force,
                corr_duration=0.5,
                sampling_rate=sampling_rate,
            )
            learned_movement_pattern = [LMP for _ in range(spine_activity.shape[1])]
            (
                rwd_spine_movements,
                rwd_spine_LMP_correlation,
                rwd_spine_movement_reliability,
                rwd_spine_movement_specificity,
                _,
            ) = quantify_movement_quality(
                mouse,
                spine_activity,
                lever_active_rwd,
                lever_force,
                corr_duration=0.5,
                sampling_rate=sampling_rate,
            )
            (
                dendrite_movements,
                dendrite_LMP_correlation,
                dendrite_movement_reliability,
                dendrite_movement_specificity,
                _,
            ) = quantify_movement_quality(
                mouse,
                dendrite_activity,
                lever_active,
                lever_force,
                corr_duration=0.5,
                sampling_rate=sampling_rate,
            )
            (
                rwd_dendrite_movements,
                rwd_dendrite_LMP_correlation,
                rwd_dendrite_movement_reliability,
                rwd_dendrite_movement_specificity,
                _,
            ) = quantify_movement_quality(
                mouse,
                dendrite_activity,
                lever_active_rwd,
                lever_force,
                corr_duration=0.5,
                sampling_rate=sampling_rate,
            )

            ## Get fraction rewarded movements
            spine_frac_rwd_movements = [
                x.shape[0] / y.shape[0]
                for x, y in zip(rwd_spine_movements, spine_movements)
            ]
            dendrite_frac_rwd_movements = [
                x.shape[0] / y.shape[0]
                for x, y in zip(rwd_dendrite_movements, dendrite_movements)
            ]

            ## Determine correlation of spine and dendrite movements
            spine_dend_move_corr = correlate_spine_dendrite_movements(
                spine_movements,
                dendrite_movements,
                avg=False,
            )
            spine_dend_move_corr_avg = correlate_spine_dendrite_movements(
                spine_movements,
                dendrite_movements,
                avg=True,
            )
            rwd_spine_dend_move_corr = correlate_spine_dendrite_movements(
                rwd_spine_movements,
                rwd_dendrite_movements,
                avg=False,
            )
            rwd_spine_dend_move_corr_avg = correlate_spine_dendrite_movements(
                rwd_spine_movements,
                rwd_dendrite_movements,
                avg=True,
            )
            print(f"------ Complete {time.process_time() - mvmt_time} seconds")

            # Perform local coactivity analyses
            print(f"---- Calculating inter-spine coactivity rates")
            coactivity_time = time.process_time()

            # Get distance-dependent coactivity rates
            (
                distance_coactivity_rate,
                distance_coactivity_rate_norm,
                avg_local_coactivity_rate,
                avg_local_coactivity_rate_norm,
                relative_local_coactivity_rate,
                relative_local_coactivity_rate_norm,
                position_bins,
            ) = distance_coactivity_rate_analysis(
                spine_activity,
                spine_positions,
                spine_flags,
                spine_groupings,
                bin_size=5,
                cluster_dist=cluster_dist,
                iterations=500,
                sampling_rate=sampling_rate,
            )

            # Get fraction coactive and spine num during local coactivity
            (
                fraction_coactive,
                avg_coactive_spine_num,
                coactivity_matrix,
                noncoactivity_matrix,
            ) = local_coactivity_properties(
                spine_activity,
                spine_flags,
                spine_positions,
                spine_groupings,
                cluster_dist,
            )

            # Calculate weighted coactivity rate
            (
                distance_weighted_coactivity_rate,
                distance_weighted_coactivity_rate_norm,
                avg_local_weighted_coactivity_rate,
                avg_local_weighted_coactivity_rate_norm,
                _,
            ) = calculate_distance_weighted_coactivity(
                spine_activity,
                spine_dFoF,
                spine_positions,
                spine_flags,
                spine_groupings,
                bin_size=5,
                cluster_dist=cluster_dist,
                iterations=500,
                sampling_rate=sampling_rate,
            )

            print(f"------ Complete {time.process_time() - coactivity_time} seconds")

            # Assess movement encoding properties
            print(f"---- Quantifying local coactivity movement quality")
            local_mvmt_time = time.process_time()
            (
                coactive_movements,
                coactive_LMP_correlation,
                coactive_movement_reliability,
                coactive_movement_specificity,
                _,
            ) = quantify_movement_quality(
                mouse,
                coactivity_matrix,
                lever_active,
                lever_force,
                corr_duration=0.5,
                sampling_rate=sampling_rate,
            )
            (
                rwd_coactive_movements,
                rwd_coactive_LMP_correlation,
                rwd_coactive_movement_reliability,
                rwd_coactive_movement_specificity,
                _,
            ) = quantify_movement_quality(
                mouse,
                coactivity_matrix,
                lever_active_rwd,
                lever_force,
                corr_duration=0.5,
                sampling_rate=sampling_rate,
            )
            ## Also do it for noncoactive events
            (
                noncoactive_movements,
                noncoactive_LMP_correlation,
                noncoactive_movement_reliability,
                noncoactive_movement_specificity,
                _,
            ) = quantify_movement_quality(
                mouse,
                noncoactivity_matrix,
                lever_active,
                lever_force,
                corr_duration=0.5,
                sampling_rate=sampling_rate,
            )
            (
                rwd_noncoactive_movements,
                rwd_noncoactive_LMP_correlation,
                rwd_noncoactive_movement_reliability,
                rwd_noncoactive_movement_specificity,
                _,
            ) = quantify_movement_quality(
                mouse,
                noncoactivity_matrix,
                lever_active_rwd,
                lever_force,
                corr_duration=0.5,
                sampling_rate=sampling_rate,
            )
            ## Get fraction of movements active vs coactive
            frac_movements_coactive = [
                x.shape[0] / y.shape[0]
                for x, y in zip(coactive_movements, spine_movements)
            ]
            frac_rwd_movements_coactive = [
                x.shape[0] / y.shape[0]
                for x, y in zip(rwd_coactive_movements, rwd_spine_movements)
            ]
            coactive_frac_rwd_movements = [
                x.shape[0] / y.shape[0]
                for x, y in zip(rwd_coactive_movements, coactive_movements)
            ]

            ## Determine correlation of coactive and dendrite movements
            coactive_dend_move_corr = correlate_spine_dendrite_movements(
                coactive_movements,
                dendrite_movements,
                avg=False,
            )
            coactive_dend_move_corr_avg = correlate_spine_dendrite_movements(
                coactive_movements,
                dendrite_movements,
                avg=True,
            )
            rwd_coactive_dend_move_corr = correlate_spine_dendrite_movements(
                rwd_coactive_movements,
                rwd_dendrite_movements,
                avg=False,
            )
            rwd_coactive_dend_move_corr_avg = correlate_spine_dendrite_movements(
                rwd_coactive_movements,
                rwd_dendrite_movements,
                avg=True,
            )
            ## Also do for noncoactive events
            noncoactive_dend_move_corr = correlate_spine_dendrite_movements(
                noncoactive_movements,
                dendrite_movements,
                avg=False,
            )
            noncoactive_dend_move_corr_avg = correlate_spine_dendrite_movements(
                noncoactive_movements,
                dendrite_movements,
                avg=True,
            )
            rwd_noncoactive_dend_move_corr = correlate_spine_dendrite_movements(
                rwd_noncoactive_movements,
                rwd_dendrite_movements,
                avg=False,
            )
            rwd_noncoactive_dend_move_corr_avg = correlate_spine_dendrite_movements(
                rwd_noncoactive_movements,
                rwd_dendrite_movements,
                avg=True,
            )

            print(f"------ Complete {time.process_time() - local_mvmt_time} seconds")

            # Perform spatial analyses
            print(f"---- Performing spatial and nearby spine analyses")
            nearby_time = time.process_time()

            # Perform spatial clustering
            ## Calculate volume changes
            relative_volumes = np.zeros(spine_activity.shape[1]) * np.nan
            rel_vols, spine_idxs = calculate_volume_change(
                volume_list=[spine_volumes, followup_volumes],
                flag_list=[spine_flags, followup_flags],
                norm=False,
                exclude="Shaft Spine",
            )
            relative_volumes[spine_idxs] = rel_vols[-1]
            ## Classify plasticity
            enlarged, shrunken, stable = classify_plasticity(
                relative_volumes=relative_volumes,
                threshold=THRESH,
                norm=False,
            )
            enlarged = np.array(enlarged)
            shrunken = np.array(shrunken)
            stable = np.array(stable)

            # Nearest neighbor analysis to sLTP spines
            (
                local_nn_sLTP,
                shuff_nn_sLTP,
            ) = spatial_clustering(
                spine_data=enlarged,
                spine_positions=spine_positions,
                spine_flags=spine_flags,
                spine_groupings=spine_groupings,
                partner_list=None,
                method="nearest",
                cluster_dist=cluster_dist,
                iterations=10000,
            )
            # Nearest neighbor analysis to sLTD spines
            (
                local_nn_sLTD,
                shuff_nn_sLTD,
            ) = spatial_clustering(
                spine_data=shrunken,
                spine_positions=spine_positions,
                spine_flags=spine_flags,
                spine_groupings=spine_groupings,
                partner_list=None,
                method="nearest",
                cluster_dist=cluster_dist,
                iterations=10000,
            )

            # Calulate average local coactivity of nearby stable spines
            stable_spine_local_coactivity_distribution, _ = (
                variable_spatial_distribution(
                    spine_data=avg_local_coactivity_rate,
                    spine_positions=spine_positions,
                    spine_flags=spine_flags,
                    spine_groupings=spine_groupings,
                    partner_list=stable,
                    bin_size=5,
                )
            )
            stable_spine_local_coactivity_distribution_norm, _ = (
                variable_spatial_distribution(
                    spine_data=avg_local_coactivity_rate_norm,
                    spine_positions=spine_positions,
                    spine_flags=spine_flags,
                    spine_groupings=spine_groupings,
                    partner_list=stable,
                    bin_size=5,
                )
            )

            print(f"------ Complete {time.process_time() - nearby_time} seconds")

            # Perform spine-dendrite coincident analysis
            print(f"---- Calculating spine-dendrite event rate")
            coincident_time = time.process_time()

            # Calculate spine-dendrite coincident activity rates
            (
                dendrite_coincident_rate,
                dendrite_weighted_coincident_rate,
                dendrite_coincident_rate_norm,
                dendrite_weighted_coincident_rate_norm,
                dendrite_coincident_matrix,
                dendrite_noncoincident_matrix,
                spine_fraction_coincident,
                relative_onsets,
                spine_coincident_traces,
                dendrite_coincident_traces,
                coincident_event_num,
            ) = dendritic_coactivity_analysis(
                spine_activity,
                spine_dFoF,
                dendrite_activity,
                dendrite_dFoF,
                spine_flags,
                activity_window,
                sampling_rate,
                iterations=500,
            )

            # Repeat when spines are locally coactive
            (
                conj_coincident_rate,
                _,
                conj_coincident_rate_norm,
                _,
                conj_coincident_matrix,
                conj_noncoincident_matrix,
                conj_fraction_coincident,
                conj_relative_onsets,
                conj_spine_coincident_traces,
                conj_dendrite_coincident_traces,
                conj_coincident_event_num,
            ) = dendritic_coactivity_analysis(
                coactivity_matrix,
                spine_dFoF,
                dendrite_activity,
                dendrite_dFoF,
                spine_flags,
                activity_window,
                sampling_rate,
                iterations=500,
            )

            # Repeat when spines are not locally coactive
            (
                nonconj_coincident_rate,
                _,
                nonconj_coincident_rate_norm,
                _,
                nonconj_coincident_matrix,
                nonconj_noncoincident_matrix,
                nonconj_fraction_coincident,
                nonconj_relative_onsets,
                nonconj_spine_coincident_traces,
                nonconj_dendrite_coincident_traces,
                nonconj_coincident_event_num,
            ) = dendritic_coactivity_analysis(
                noncoactivity_matrix,
                spine_dFoF,
                dendrite_activity,
                dendrite_dFoF,
                spine_flags,
                activity_window,
                sampling_rate,
                iterations=500,
            )

            # Calculate fraction of coincident events that are locally coactive
            fraction_conj = (
                conj_coincident_event_num - nonconj_coincident_event_num
            ) / (conj_coincident_event_num + nonconj_coincident_event_num)

            print(f"------ Complete {time.process_time() - coincident_time} seconds")

            # Movement encoding properties
            # Assess movement encoding properties
            ## All coincident events
            print(f"---- Quantifying coincident movement quality")
            coincident_mvmt_time = time.process_time()
            (
                coincident_movements,
                coincident_LMP_correlation,
                coincident_movement_reliability,
                coincident_movement_specificity,
                _,
            ) = quantify_movement_quality(
                mouse,
                dendrite_coincident_matrix,
                lever_active,
                lever_force,
                corr_duration=0.5,
                sampling_rate=sampling_rate,
            )
            (
                rwd_coincident_movements,
                rwd_coincident_LMP_correlation,
                rwd_coincident_movement_reliability,
                rwd_coincident_movement_specificity,
                _,
            ) = quantify_movement_quality(
                mouse,
                dendrite_coincident_matrix,
                lever_active_rwd,
                lever_force,
                corr_duration=0.5,
                sampling_rate=sampling_rate,
            )
            isolated_matrix = noncoactivity_matrix * dendrite_noncoincident_matrix

            (
                noncoincident_movements,
                noncoincident_LMP_correlation,
                noncoincident_movement_reliability,
                noncoincident_movement_specificity,
                _,
            ) = quantify_movement_quality(
                mouse,
                isolated_matrix,
                lever_active,
                lever_force,
                corr_duration=0.5,
                sampling_rate=sampling_rate,
            )
            (
                rwd_noncoincident_movements,
                rwd_noncoincident_LMP_correlation,
                rwd_noncoincident_movement_reliability,
                rwd_noncoincident_movement_specificity,
                _,
            ) = quantify_movement_quality(
                mouse,
                isolated_matrix,
                lever_active_rwd,
                lever_force,
                corr_duration=0.5,
                sampling_rate=sampling_rate,
            )

            ## Get fraction of movements active vs coactive
            frac_movements_coincident = [
                x.shape[0] / y.shape[0]
                for x, y in zip(coincident_movements, spine_movements)
            ]
            coincident_frac_rwd_movements = [
                x.shape[0] / y.shape[0]
                for x, y in zip(rwd_coincident_movements, coincident_movements)
            ]

            ## All coincident events with coactivity
            (
                conj_movements,
                conj_LMP_correlation,
                conj_movement_reliability,
                conj_movement_specificity,
                _,
            ) = quantify_movement_quality(
                mouse,
                conj_coincident_matrix,
                lever_active,
                lever_force,
                corr_duration=0.5,
                sampling_rate=sampling_rate,
            )
            (
                rwd_conj_movements,
                rwd_conj_LMP_correlation,
                rwd_conj_movement_reliability,
                rwd_conj_movement_specificity,
                _,
            ) = quantify_movement_quality(
                mouse,
                conj_coincident_matrix,
                lever_active_rwd,
                lever_force,
                corr_duration=0.5,
                sampling_rate=sampling_rate,
            )

            ## All coincident events without coactivity
            (
                nonconj_movements,
                nonconj_LMP_correlation,
                nonconj_movement_reliability,
                nonconj_movement_specificity,
                _,
            ) = quantify_movement_quality(
                mouse,
                nonconj_coincident_matrix,
                lever_active,
                lever_force,
                corr_duration=0.5,
                sampling_rate=sampling_rate,
            )
            (
                rwd_nonconj_movements,
                rwd_nonconj_LMP_correlation,
                rwd_nonconj_movement_reliability,
                rwd_nonconj_movement_specificity,
                _,
            ) = quantify_movement_quality(
                mouse,
                nonconj_coincident_matrix,
                lever_active_rwd,
                lever_force,
                corr_duration=0.5,
                sampling_rate=sampling_rate,
            )

            print(
                f"------ Complete {time.process_time() - coincident_mvmt_time} seconds"
            )

            # Store some analysis parameters
            analysis_parameters = {
                "Sampling Rate": sampling_rate,
                "Activity Window": activity_window,
                "FOV type": fov_type,
                "position_bins": position_bins,
                "cluster_dist": cluster_dist,
            }

            # Package data for final output
            analyzed_data = {
                "mouse_id": mouse,
                "FOV": FOV,
                "session": session,
                "parameters": analysis_parameters,
                "spine_flags": spine_flags,
                "followup_flags": followup_flags,
                "spine_positions": spine_positions,
                "followup_positions": followup_positions,
                "dendrite_ids": dendrite_ids,
                "dendrite_number": dendrite_number,
                "dendrite_branch_order": dendrite_branch_order,
                "movement_spines": movement_spines,
                "rwd_movement_spines": rwd_movement_spines,
                "nonmovement_spines": nonmovement_spines,
                "movement_dendrites": movement_dendrites,
                "rwd_movement_dendrites": rwd_movement_dendrites,
                "nonmovement_dendrites": nonmovement_dendrites,
                "spine_volumes": spine_volumes,
                "followup_volumes": followup_volumes,
                "relative_volumes": relative_volumes,
                "spine_activity_rate": spine_activity_rate,
                "dendrite_activity_rate": dendrite_activity_rate,
                "spine_SNR": spine_SNR,
                "dendrite_SNR": dendrite_SNR,
                "spine_event_amp": spine_event_amp,
                "dend_event_amp": dend_event_amp,
                "spine_noise": spine_noise,
                "dendrite_noise": dendrite_noise,
                "spine_movement_traces": spine_movement_traces,
                "spine_movement_amplitudes": spine_movement_amplitudes,
                "spine_movement_onsets": spine_movement_onsets,
                "dendrite_movement_traces": dendrite_movement_traces,
                "dendrite_movement_amplitudes": dendrite_movement_amplitudes,
                "dendrite_movement_onsets": dendrite_movement_onsets,
                "learned_movement_pattern": learned_movement_pattern,
                "spine_movements": spine_movements,
                "spine_LMP_correlation": spine_LMP_correlation,
                "spine_movement_reliability": spine_movement_reliability,
                "spine_movement_specificity": spine_movement_specificity,
                "rwd_spine_movements": rwd_spine_movements,
                "rwd_spine_LMP_correlation": rwd_spine_LMP_correlation,
                "rwd_spine_movement_reliability": rwd_spine_movement_reliability,
                "rwd_spine_movement_specificity": rwd_spine_movement_specificity,
                "dendrite_movements": dendrite_movements,
                "dendrite_LMP_correlation": dendrite_LMP_correlation,
                "dendrite_movement_reliability": dendrite_movement_reliability,
                "dendrite_movement_specificity": dendrite_movement_specificity,
                "rwd_dendrite_movements": rwd_dendrite_movements,
                "rwd_dendrite_LMP_correlation": rwd_dendrite_LMP_correlation,
                "rwd_dendrite_movement_reliability": rwd_dendrite_movement_reliability,
                "rwd_dendrite_movement_specificity": rwd_dendrite_movement_specificity,
                "spine_frac_rwd_movements": spine_frac_rwd_movements,
                "dendrite_frac_rwd_movements": dendrite_frac_rwd_movements,
                "spine_dend_move_corr": spine_dend_move_corr,
                "spine_dend_move_corr_avg": spine_dend_move_corr_avg,
                "rwd_spine_dend_move_corr": rwd_spine_dend_move_corr,
                "rwd_spine_dend_move_corr_avg": rwd_spine_dend_move_corr_avg,
                "distance_coactivity_rate": distance_coactivity_rate,
                "distance_coactivity_rate_norm": distance_coactivity_rate_norm,
                "avg_local_coactivity_rate": avg_local_coactivity_rate,
                "avg_local_coactivity_rate_norm": avg_local_coactivity_rate_norm,
                "relative_local_coactivity_rate": relative_local_coactivity_rate,
                "relative_local_coactivity_rate_norm": relative_local_coactivity_rate_norm,
                "fraction_coactive": fraction_coactive,
                "avg_coactive_spine_num": avg_coactive_spine_num,
                "distance_weighted_coactivity_rate": distance_weighted_coactivity_rate,
                "distance_weighted_coactivity_rate_norm": distance_weighted_coactivity_rate_norm,
                "avg_local_weighted_coactivity_rate": avg_local_weighted_coactivity_rate,
                "avg_local_weighted_coactivity_rate_norm": avg_local_weighted_coactivity_rate_norm,
                "coactive_movements": coactive_movements,
                "coactive_LMP_correlation": coactive_LMP_correlation,
                "coactive_movement_reliability": coactive_movement_reliability,
                "coactive_movement_specificity": coactive_movement_specificity,
                "rwd_coactive_movements": rwd_coactive_movements,
                "rwd_coactive_LMP_correlation": rwd_coactive_LMP_correlation,
                "rwd_coactive_movement_reliability": rwd_coactive_movement_reliability,
                "rwd_coactive_movement_specificity": rwd_coactive_movement_specificity,
                "noncoactive_movements": noncoactive_movements,
                "noncoactive_LMP_correlation": noncoactive_LMP_correlation,
                "noncoactive_movement_reliability": noncoactive_movement_reliability,
                "noncoactive_movement_specificity": noncoactive_movement_specificity,
                "rwd_noncoactive_movements": rwd_noncoactive_movements,
                "rwd_noncoactive_LMP_correlation": rwd_noncoactive_LMP_correlation,
                "rwd_noncoactive_movement_reliability": rwd_noncoactive_movement_reliability,
                "rwd_noncoactive_movement_specificity": rwd_noncoactive_movement_specificity,
                "fraction_movements_coactive": frac_movements_coactive,
                "frac_rwd_movements_coactive": frac_rwd_movements_coactive,
                "coactive_frac_rwd_movements": coactive_frac_rwd_movements,
                "coactive_dend_move_corr": coactive_dend_move_corr,
                "coactive_dend_move_corr_avg": coactive_dend_move_corr_avg,
                "rwd_coactive_dend_move_corr": rwd_coactive_dend_move_corr,
                "rwd_coactive_dend_move_corr_avg": rwd_coactive_dend_move_corr_avg,
                "noncoactive_dend_move_corr": noncoactive_dend_move_corr,
                "noncoactive_dend_move_corr_avg": noncoactive_dend_move_corr_avg,
                "rwd_noncoactive_dend_move_corr": rwd_noncoactive_dend_move_corr,
                "rwd_nocoactive_dend_move_corr_avg": rwd_noncoactive_dend_move_corr_avg,
                "local_nn_sLTP": local_nn_sLTP,
                "shuff_nn_sLTP": shuff_nn_sLTP,
                "local_nn_sLTD": local_nn_sLTD,
                "shuff_nn_sLTD": shuff_nn_sLTD,
                "stable_spine_local_coactivity_distribution": stable_spine_local_coactivity_distribution,
                "stable_spine_local_coactivity_distribution_norm": stable_spine_local_coactivity_distribution_norm,
                "dendrite_coincident_rate": dendrite_coincident_rate,
                "dendrite_weighted_coincident_rate": dendrite_weighted_coincident_rate,
                "dendrite_coincident_rate_norm": dendrite_coincident_rate_norm,
                "dendrite_weighted_coincident_rate_norm": dendrite_weighted_coincident_rate_norm,
                "spine_fraction_coincident": spine_fraction_coincident,
                "relative_onsets": relative_onsets,
                "spine_coincident_traces": spine_coincident_traces,
                "dendrite_coincident_traces": dendrite_coincident_traces,
                "conj_coincident_rate": conj_coincident_rate,
                "conj_coincident_rate_norm": conj_coincident_rate_norm,
                "conj_fraction_coincident": conj_fraction_coincident,
                "conj_relative_onsets": conj_relative_onsets,
                "conj_spine_coincident_traces": conj_spine_coincident_traces,
                "conj_dendrite_coincident_traces": conj_dendrite_coincident_traces,
                "nonconj_coincident_rate": nonconj_coincident_rate,
                "nonconj_coincident_rate_norm": nonconj_coincident_rate_norm,
                "nonconj_fraction_coincident": nonconj_fraction_coincident,
                "nonconj_relative_onsets": nonconj_relative_onsets,
                "nonconj_spine_coincident_traces": nonconj_spine_coincident_traces,
                "nonconj_dendrite_coincident_traces": nonconj_dendrite_coincident_traces,
                "fraction_conj": fraction_conj,
                "coincident_movements": coincident_movements,
                "coincident_LMP_correlation": coincident_LMP_correlation,
                "coincident_movement_reliability": coincident_movement_reliability,
                "coincident_movement_specificity": coincident_movement_specificity,
                "rwd_coincident_movements": rwd_coincident_movements,
                "rwd_coincident_LMP_correlation": rwd_coincident_LMP_correlation,
                "rwd_coincident_movement_reliability": rwd_coincident_movement_reliability,
                "rwd_coincident_movement_specificity": rwd_coincident_movement_specificity,
                "noncoincident_movements": noncoincident_movements,
                "noncoincident_LMP_correlation": noncoincident_LMP_correlation,
                "noncoincident_movement_reliability": noncoincident_movement_reliability,
                "noncoincident_movement_specificity": noncoincident_movement_specificity,
                "rwd_noncoincident_movements": rwd_noncoincident_movements,
                "rwd_noncoincident_LMP_correlation": rwd_noncoincident_LMP_correlation,
                "rwd_noncoincident_movement_reliability": rwd_noncoincident_movement_reliability,
                "rwd_noncoincident_movement_specificity": rwd_noncoincident_movement_specificity,
                "frac_movements_coincident": frac_movements_coincident,
                "coincident_frac_rwd_movements": coincident_frac_rwd_movements,
                "conj_movements": conj_movements,
                "conj_LMP_correlation": conj_LMP_correlation,
                "conj_movement_reliability": conj_movement_reliability,
                "conj_movement_specificity": conj_movement_specificity,
                "rwd_conj_movements": rwd_conj_movements,
                "rwd_conj_LMP_correlation": rwd_conj_LMP_correlation,
                "rwd_conj_movement_reliability": rwd_conj_movement_reliability,
                "rwd_conj_movement_specificity": rwd_conj_movement_specificity,
                "nonconj_movements": nonconj_movements,
                "nonconj_LMP_correlation": nonconj_LMP_correlation,
                "nonconj_movement_reliability": nonconj_movement_reliability,
                "nonconj_movement_specificity": nonconj_movement_specificity,
                "rwd_nonconj_movements": rwd_nonconj_movements,
                "rwd_nonconj_LMP_correlation": rwd_nonconj_LMP_correlation,
                "rwd_nonconj_movement_reliability": rwd_nonconj_movement_reliability,
                "rwd_nonconj_movement_specificity": rwd_nonconj_movement_specificity,
            }

            # Save individual data if specified
            if save_ind:
                save_output(analyzed_data)

            # Append data to list
            analyzed_data_list.append(analyzed_data)

    # Save grouped data if specified
    if save_grouped:
        grouped_data = join_analyzed_datasets(analyzed_data_list, save=True)


def save_output(data_dict):
    """Function to save analyzed data output"""
    initial_path = r"G:\Spine_Project_Data"
    save_path = os.path.join(
        initial_path,
        data_dict["mouse_id"],
        "coactivity_data",
        data_dict["FOV"],
        data_dict["session"],
    )
    if not os.path.isdir(save_path):
        os.makedirs(save_path)

    fname = f'{data_dict["mouse_id"]}_{data_dict["FOV"]}_{data_dict["session"]}_coactivity_data'
    save_pickle(fname, data_dict, save_path)
