import os

import numpy as np
import scipy.signal as sysignal

from Distinct_Synaptic_Plasticity_Rules.Utilities import data_utilities as d_utils
from Distinct_Synaptic_Plasticity_Rules.Utilities.activity_timestamps import (
    get_activity_timestamps,
    refine_activity_timestamps,
)
from Distinct_Synaptic_Plasticity_Rules.Utilities.save_load_pickle import (
    load_pickle,
    save_pickle,
)


def analyze_dual_plane_data(
    mouse_list,
    save=False,
    save_path=None,
):
    """Function to analyze the dual plane somatic and dendritic imaging
    datasets. Combines data across mice and FOVs

    INPUT PARAMETERS
        mouse_list - list of str specifying the mice we wish to analyze

        save - boolean of whether to save the output or not

        save_path - str specifying where to save the data

    """
    # Load the datasets
    initial_path = r"G:\Spine_Project_Data"
    datasets = []
    for mouse in mouse_list:
        top_dir = os.path.join(initial_path, mouse, "dual_plane")
        FOVs = next(os.walk(top_dir))[1]
        for FOV in FOVs:
            FOV_path = os.path.join(top_dir, FOV)
            fname = f"{mouse}_{FOV}_processed_dual_plane_data"
            file = os.path.join(FOV_path, fname)
            data = load_pickle([file])[0]
            datasets.append(data)

    # Set up some outputs
    a_somatic_amplitudes = []
    apical_amplitudes = []
    other_apical_amplitudes = []
    b_somatic_amplitudes = []
    basal_amplitudes = []
    other_basal_amplitudes = []
    other_apical_across_amplitudes = []

    # Iterate through each dataset
    for dataset in datasets:
        apical_activity = dataset["apical_activity"]
        basal_activity = dataset["basal_activity"]
        apical_dFoF_norm = dataset["apical_dFoF_norm"]
        basal_dFoF_norm = dataset["basal_dFoF_norm"]
        a_somatic_dFoF_norm = dataset["a_somatic_dFoF_norm"]
        b_somatic_dFoF_norm = dataset["b_somatic_dFoF_norm"]

        # Keep track of apical and basal dendrites
        fov_groupings = np.concatenate(
            [
                np.zeros(dataset["apical_activity"].shape[1]),
                np.ones(dataset["basal_activity"].shape[1]),
            ]
        )

        # Combine the data
        dend_activity = np.hstack((apical_activity, basal_activity))
        dend_dFoF_norm = np.hstack((apical_dFoF_norm, basal_dFoF_norm))
        soma_dFoF_norm = np.hstack((a_somatic_dFoF_norm, b_somatic_dFoF_norm))

        # Analyze each dendrite seperately
        for dend, grouping in enumerate(fov_groupings):
            if grouping == 0:
                curr_fov = "apical"
            elif grouping == 1:
                curr_fov = "basal"

            # Pull relevant data
            d_dFoF = dend_dFoF_norm[:, dend]
            d_activity = dend_activity[:, dend]
            s_dFoF = soma_dFoF_norm[:, dend]

            # Get dendrite activity timestamps
            dend_events = get_activity_timestamps(d_activity)
            dend_events = [x[0] for x in dend_events]
            dend_events = refine_activity_timestamps(
                dend_events,
                window=(-1, 4),
                max_len=len(d_activity),
                sampling_rate=dataset["sampling_rate"],
            )

            # Get amps of paired events between dendrite and soma
            dend_amps_norm, soma_amps_norm = analyze_paried_events(
                dend_events,
                d_dFoF,
                s_dFoF,
                activity_window=(-1, 4),
                sampling_rate=dataset["sampling_rate"],
            )

            # Get amps of paired events between different dendrites
            other_same_dend_amps_norm = []
            other_across_dend_amps_norm = []

            for partner, p_grouping in enumerate(fov_groupings):
                ## Skip if same dendrite
                if dend == partner:
                    continue

                _, other_amps = analyze_paried_events(
                    dend_events,
                    d_dFoF,
                    dend_dFoF_norm[:, partner],
                    activity_window=(-1, 4),
                    sampling_rate=dataset["sampling_rate"],
                )

                if p_grouping == grouping:
                    other_same_dend_amps_norm.append(other_amps)
                else:
                    other_across_dend_amps_norm.append(other_amps)

            if curr_fov == "apical":
                a_somatic_amplitudes.append(soma_amps_norm)
                apical_amplitudes.append(dend_amps_norm)
                other_apical_amplitudes.append(other_same_dend_amps_norm)
                other_apical_across_amplitudes.append(other_across_dend_amps_norm)

            elif curr_fov == "basal":
                b_somatic_amplitudes.append(soma_amps_norm)
                basal_amplitudes.append(dend_amps_norm)
                other_basal_amplitudes.append(other_same_dend_amps_norm)

    dual_plane_data = {
        "a_somatic_amplitudes": a_somatic_amplitudes,
        "b_somatic_amplitudes": b_somatic_amplitudes,
        "apical_amplitudes": apical_amplitudes,
        "basal_amplitudes": basal_amplitudes,
        "other_apical_amplitudes": other_apical_amplitudes,
        "other_basal_amplitudes": other_basal_amplitudes,
        "other_apical_across_amplitudes": other_apical_across_amplitudes,
    }

    if save:
        if save_path is None:
            save_path = "G:\Spine_Project_Data\grouped\dual_plane"
        if not os.path.isdir(save_path):
            os.makedirs(save_path)
        save_name = "analyzed_dual_plane_data"
        save_pickle(save_name, dual_plane_data, save_path)


def analyze_paried_events(
    timestamps,
    dend_dFoF,
    soma_dFoF,
    activity_window,
    sampling_rate,
):
    """Helper function to analyze the amplitudes of paired somatic and dendritic events"""
    DISTANCE = 0.5 * sampling_rate
    # Get traces around timestamps
    dend_traces, _ = d_utils.get_trace_mean_sem(
        dend_dFoF.reshape(-1, 1),
        ["Dend"],
        timestamps,
        window=activity_window,
        sampling_rate=sampling_rate,
    )
    soma_traces, _ = d_utils.get_trace_mean_sem(
        soma_dFoF.reshape(-1, 1),
        ["Soma"],
        timestamps,
        window=activity_window,
        sampling_rate=sampling_rate,
    )
    dend_traces = dend_traces["Dend"]
    soma_traces = soma_traces["Soma"]
    # Set up outputs
    dend_amps = np.zeros(dend_traces.shape[1])
    soma_amps = np.zeros(dend_traces.shape[1])

    # Analyze each paired event
    for event in range(dend_traces.shape[1]):
        d_trace = dend_traces[:, event]
        s_trace = soma_traces[:, event]
        # Smooth the traces
        d_smooth = sysignal.savgol_filter(d_trace, 11, 3)
        s_smooth = sysignal.savgol_filter(s_trace, 11, 3)
        # d_smooth = d_trace
        # s_smooth = s_trace

        # Find peaks
        d_med = np.nanmedian(d_smooth)
        d_std = np.nanstd(d_smooth)
        d_height = d_med + d_std
        s_med = np.nanmedian(s_smooth)
        s_std = np.nanstd(s_smooth)
        s_height = s_med + s_std

        d_peaks, d_props = sysignal.find_peaks(
            d_smooth,
            height=d_height,
            distance=DISTANCE,
        )
        s_peaks, s_props = sysignal.find_peaks(
            s_smooth,
            height=s_height,
            distance=DISTANCE,
        )

        # Get max amplitudes
        d_amps = d_props["peak_heights"]
        s_amps = s_props["peak_heights"]
        ## Dendrite
        try:
            d_max_amp = np.max(d_amps)
            d_max_peak = d_peaks[np.argmax(d_amps)]
        except ValueError:
            d_max_amp = np.max(d_smooth)
            d_max_peak = np.argmax(d_smooth)
        ## Soma
        try:
            s_max_amp = np.max(s_amps)
            s_max_peak = s_peaks[np.argmax(s_amps)]
        except ValueError:
            s_max_amp = s_smooth[d_max_peak]
            s_max_peak = d_max_peak

        # Store data
        dend_amps[event] = d_max_amp
        soma_amps[event] = s_max_amp

    return dend_amps, soma_amps
