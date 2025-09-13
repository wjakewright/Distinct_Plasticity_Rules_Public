import os

import numpy as np
import scipy.signal as sysignal

from Distinct_Synaptic_Plasticity_Rules.Utilities.save_load_pickle import (
    save_pickle,
    load_pickle,
)
from Distinct_Synaptic_Plasticity_Rules.Utilities.event_properties_v2 import (
    calculate_SNR,
)


def reanalyze_event_properties(data_list):
    """FUnction to analyze dendritic events"""
    initial_path = r"G:\Spine_Project_Data"

    for data in data_list:
        mouse_id = data["mouse_id"]
        FOV = data["FOV"]
        session = data["session"]
        print(mouse_id)
        # Load in the processed data
        load_path = os.path.join(initial_path, mouse_id, "spine_data", FOV)
        load_name = f"{mouse_id}_{FOV}_{session}_dual_spine_data"
        activity_data = load_pickle([os.path.join(load_path, load_name)])[0]

        spine_activity = activity_data["spine_GluSnFr_activity"]
        spine_dFoF = activity_data["spine_GluSnFr_processed_dFoF"]

        dend_activity = activity_data["dendrite_calcium_activity"]
        dend_dFoF = activity_data["dendrite_calcium_processed_dFoF"]

        spine_SNR, spine_amps, spine_noise, _, _, _ = calculate_SNR(
            spine_activity, spine_dFoF
        )

        dend_SNR, dend_amps, dend_noise, dend_taus, dend_traces, dend_scaled_traces = (
            calculate_SNR(dend_activity, dend_dFoF)
        )

        data["spine_event_amp"] = spine_amps
        data["dend_event_amp"] = dend_amps
        data["spine_noise"] = spine_noise
        data["dend_noise"] = dend_noise
        data["spine_SNR"] = spine_SNR
        data["dend_SNR"] = dend_SNR
        data["dend_event_taus"] = dend_taus
        data["dend_event_traces"] = dend_traces
        data["dend_scaled_traces"] = dend_scaled_traces

        # SAve the data
        save_path = os.path.join(
            initial_path, mouse_id, "coactivity_data", FOV, session
        )
        save_name = f"{mouse_id}_{FOV}_{session}_coactivity_data"

        save_pickle(save_name, data, save_path)
