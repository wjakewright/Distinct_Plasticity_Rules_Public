import os

import numpy as np

from Distinct_Synaptic_Plasticity_Rules.Utilities import data_utilities as d_utils
from Distinct_Synaptic_Plasticity_Rules.Utilities.activity_timestamps import (
    get_activity_timestamps,
    refine_activity_timestamps,
)
from Distinct_Synaptic_Plasticity_Rules.Utilities.mean_trace_functions import (
    analyze_event_activity,
)
from Distinct_Synaptic_Plasticity_Rules.Utilities.join_analyzed_datasets import (
    join_analyzed_datasets,
)
from Distinct_Synaptic_Plasticity_Rules.Utilities.save_load_pickle import (
    load_pickle,
    save_pickle,
)


def analyze_kir_population_data(
    mouse_list,
    save=False,
):
    """Function to analyze kir population data

    INPUT PARAMETERS
        mouse_list - list of str specifying the mice to be analyzed

        save_grouped - boolean specifying whether or not to group all mice together
                        and save
    """

    analyzed_data = []

    # Analyze each mouse seperately
    for mouse in mouse_list:
        print("----------------------------------------")
        print(f"- Analyzing {mouse}")
        # Load the datasets
        initial_path = r"G:\Spine_Project_Data"
        data_path = os.path.join(initial_path, mouse, "kir_population_data")
        fnames = next(os.walk(data_path))[2]

        # Analyze each FOV
        for fname in fnames:
            data = load_pickle([fname], path=data_path)[0]
            # Pull data
            fov = data["fov"]
            kir_positive = data["kir_positive"]
            dFoF = data["dFoF"]
            processed_dFoF = data["processed_dFoF"]
            activity = data["activity"]
            expression_intensity = data["expression_intensity"]

            # Zscore some of the activity
            zscore_dFoF = d_utils.z_score(dFoF)
            zscore_processed_dFoF = d_utils.z_score(processed_dFoF)

            # Calculate the event rate
            event_rates = d_utils.calculate_activity_event_rate(
                activity, data["imaging_parameters"]["Sampling Rate"]
            )
            # Get chance event rates
            shuff_event_rates = chance_event_rates(
                event_rates, kir_positive, permutations=1000
            )

            # Get event amplitudes
            ## Get timestamps
            events = []
            for i in range(activity.shape[1]):
                curr_activity = activity[:, i]
                curr_activity = curr_activity[~np.isnan(curr_activity)]
                e = get_activity_timestamps(curr_activity)
                e = [x[0] for x in e]
                e = refine_activity_timestamps(
                    e,
                    (-1, 1),
                    len(curr_activity),
                    sampling_rate=data["imaging_parameters"]["Sampling Rate"],
                )
                events.append(e)
            _, amplitudes, _ = analyze_event_activity(
                dFoF=processed_dFoF,
                timestamps=events,
                activity_window=(-1, 1),
                sampling_rate=data["imaging_parameters"]["Sampling Rate"],
            )
            shuff_amplitudes = chance_event_rates(
                amplitudes,
                kir_positive,
                permutations=1000,
            )

            ind_data = {
                "mouse_id": [mouse for x in kir_positive],
                "FOV": [fov for x in kir_positive],
                "session": "test",
                "parameters": data["imaging_parameters"]["Sampling Rate"],
                "kir_ids": kir_positive,
                "dFoF": dFoF,
                "processed_dFoF": processed_dFoF,
                "activity": activity,
                "zscore_dFoF": zscore_dFoF,
                "zscore_processed_dFoF": zscore_processed_dFoF,
                "event_rates": event_rates,
                "shuff_event_rates": shuff_event_rates,
                "expression_intensity": expression_intensity,
                "amplitudes": amplitudes,
                "shuff_amplitudes": shuff_amplitudes,
            }

            analyzed_data.append(ind_data)

    # Group data together

    # pad session traces
    max_len = np.max([x["dFoF"].shape[0] for x in analyzed_data])
    padded_analyzed_data = []
    for data in analyzed_data:
        padded_dFoF = d_utils.pad_array_to_length(
            data["dFoF"], max_len, axis=0, value=np.nan
        )
        padded_processed_dFoF = d_utils.pad_array_to_length(
            data["processed_dFoF"], max_len, axis=0, value=np.nan
        )
        padded_activity = d_utils.pad_array_to_length(
            data["activity"], max_len, axis=0, value=np.nan
        )
        padded_zscore_dFoF = d_utils.pad_array_to_length(
            data["zscore_dFoF"], max_len, axis=0, value=np.nan
        )
        padded_zscore_processed_dFoF = d_utils.pad_array_to_length(
            data["zscore_processed_dFoF"], max_len, axis=0, value=np.nan
        )
        data["dFoF"] = padded_dFoF
        data["processed_dFoF"] = padded_processed_dFoF
        data["activity"] = padded_activity
        data["zscore_dFoF"] = padded_zscore_dFoF
        data["zscore_processed_dFoF"] = padded_zscore_processed_dFoF

        padded_analyzed_data.append(data)

    grouped_data = join_analyzed_datasets(padded_analyzed_data, repeat_ids=False)

    if save:
        save_path = "G:\Spine_Project_Data\grouped\kir_population"
        if not os.path.isdir(save_path):
            os.makedirs(save_path)
        save_name = "analyzed_kir_population_data"
        save_pickle(save_name, grouped_data, save_path)


def chance_event_rates(event_rates, positive, permutations=1000):
    """Helper function to get chance event rates from randomly
    selected neurons"""
    # Initialize output
    shuff_event_rates = np.zeros((permutations, len(event_rates))) * np.nan
    # Set number of positive neurons
    positive_num = len(np.nonzero(positive)[0])
    # Set up sample indexes
    positive_idxs = np.nonzero(positive)[0]
    sample_idxs = np.nonzero([not x for x in positive])[0]
    # Iterate through each shuffle
    for i in range(permutations):
        idxs = np.random.choice(sample_idxs, positive_num)
        shuff_event_rates[i, positive_idxs] = event_rates[idxs]

    return shuff_event_rates
