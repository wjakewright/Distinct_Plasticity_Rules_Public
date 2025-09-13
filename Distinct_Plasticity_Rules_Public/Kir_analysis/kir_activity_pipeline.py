import time
import os

import numpy as np

from Distinct_Synaptic_Plasticity_Rules.Utilities import data_utilities as d_utils

from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.spine_utilities import (
    load_spine_datasets,
    parse_movement_nonmovement_spines,
)

from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.distance_coactivity_rate_analysis import (
    distance_coactivity_rate_analysis,
)

from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.calculate_distance_weighted_coactivity import (
    calculate_distance_weighted_coactivity,
)

from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.structural_plasticity import (
    calculate_volume_change,
    classify_plasticity,
)

from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.spatial_clustering import (
    spatial_clustering,
)

from Distinct_Synaptic_Plasticity_Rules.Utilities.save_load_pickle import save_pickle
from Distinct_Synaptic_Plasticity_Rules.Utilities.join_analyzed_datasets import (
    join_analyzed_datasets,
)


def analyze_kir_activity(
    mouse_list,
    session,
    fov_type="apical",
    cluster_dist=10,
    save_ind=False,
    save_path=None,
):
    """Function to handle the activity analyses of kir spine
    imaging data

    INPUT PARAMETERS
        mouse_list - list of str specifying the mice to analyze

        session - str specifying the session to analyse

        fov_type - str specifying whether to analyze apical or
                    basal FOVs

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

            # Movement-related information
            movement_spines = np.array(data["movement_spines"])
            rwd_movement_spines = np.array(data["reward_movement_spines"])
            nonmovement_spines, _ = parse_movement_nonmovement_spines(
                movement_spines, rwd_movement_spines
            )

            # Normalize volume measurements based on digital zoom
            ## Convert into an estimation of spine area in um
            pix_to_um = zoom_factor / 2
            spine_volumes = (np.sqrt(raw_spine_volume) / pix_to_um) ** 2
            followup_volumes = (np.sqrt(raw_followup_volume) / pix_to_um) ** 2

            # Perform spine-centric analyses
            print(f"---- Calculating event rate")
            rate_time = time.process_time()

            # Calculate activity event frequencies
            spine_activity_rate = d_utils.calculate_activity_event_rate(
                spine_activity, sampling_rate=sampling_rate
            )

            print(f"------ Complete {time.process_time() - rate_time} seconds")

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

            print(f"------ Complete {time.process_time() - nearby_time} seconds")

            # Store some analysis parameters
            analysis_parameters = {
                "Sampling Rate": sampling_rate,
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
                "dendrite_branch_order": dendrite_branch_order,
                "movement_spines": movement_spines,
                "rwd_movement_spines": rwd_movement_spines,
                "nonmovement_spines": nonmovement_spines,
                "spine_volumes": spine_volumes,
                "followup_volumes": followup_volumes,
                "relative_volumes": relative_volumes,
                "spine_activity_rate": spine_activity_rate,
                "distance_coactivity_rate": distance_coactivity_rate,
                "distance_coactivity_rate_norm": distance_coactivity_rate - 0.5,
                "avg_local_coactivity_rate": avg_local_coactivity_rate,
                "avg_local_coactivity_rate_norm": avg_local_coactivity_rate,
                "relative_local_coactivity_rate": relative_local_coactivity_rate,
                "relative_local_coactivity_rate_norm": relative_local_coactivity_rate_norm,
                "distance_weighted_coactivity_rate": distance_weighted_coactivity_rate,
                "distance_weighted_coactivity_rate_norm": distance_weighted_coactivity_rate_norm,
                "avg_local_weighted_coactivity_rate": avg_local_weighted_coactivity_rate,
                "avg_local_weighted_coactivity_rate_norm": avg_local_weighted_coactivity_rate_norm,
                "local_nn_sLTP": local_nn_sLTP,
                "shuff_nn_sLTP": shuff_nn_sLTP,
                "local_nn_sLTD": local_nn_sLTD,
                "shuff_nn_sLTD": shuff_nn_sLTD,
            }

            # Save individual data if specified
            if save_ind:
                save_output(analyzed_data)

            # Append data to list
            analyzed_data_list.append(analyzed_data)


def save_output(data_dict):
    """Function to save analyzed data output"""
    initial_path = r"G:\Spine_Project_Data"
    save_path = os.path.join(
        initial_path,
        data_dict["mouse_id"],
        "kir_data",
        data_dict["FOV"],
        data_dict["session"],
    )
    if not os.path.isdir(save_path):
        os.makedirs(save_path)

    fname = (
        f'{data_dict["mouse_id"]}_{data_dict["FOV"]}_{data_dict["session"]}_kir_data'
    )
    save_pickle(fname, data_dict, save_path)
