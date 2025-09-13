import os

import numpy as np

from Distinct_Synaptic_Plasticity_Rules.Utilities.save_load_pickle import (
    save_pickle,
    load_pickle,
)
from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis import (
    structural_plasticity as plasticity,
)
from Distinct_Synaptic_Plasticity_Rules.Utilities.data_utilities import (
    pad_array_to_length,
)


def analyze_EGFP_data(mouse_list, fov_type, training, sessions=10, save=True):
    """Function to calculate spine volume changes in Simon's old EGFP data

    INPUT PARAMETERS
        mouse_list - list of str specifying the mice to analyze

        fov_type - str specifying the fov type to analyze

        trainig - str specifying the training condition of the mice

        save - boolean specifying whether to save the data or not

    """
    # Setup main outputs
    relative_volumes = []
    fraction_LTP = []
    fraction_LTD = []
    fraction_new = []
    fraction_elim = []

    # Iterate through each mouse, FOV, and dendrite
    for mouse in mouse_list:
        print(f"____________________________________________ \n{mouse}")
        mouse_data = load_EGFP_data(mouse, fov_type=fov_type)
        FOVs = list(mouse_data.keys())
        for FOV in FOVs:
            fov_data = mouse_data[FOV]
            curr_flags = fov_data["spine_flags"]
            curr_volumes = fov_data["spine_volumes"]
            curr_groupings = fov_data["spine_groupings"]
            curr_positions = fov_data["spine_positions"]

            ## First calculate normalized reltive spine volumes
            rel_vols, idxs = plasticity.calculate_volume_change(
                curr_volumes, curr_flags, norm=False, exclude="Shaft"
            )
            rel_vols = np.vstack(rel_vols)
            # Check it is the proper length
            if rel_vols.shape[0] != sessions:
                rel_vols = pad_array_to_length(rel_vols, sessions, axis=0)
            relative_volumes.append(rel_vols)

            temp_rel_vols = np.vstack(rel_vols)
            print(len(idxs))
            print(temp_rel_vols.shape)
            for i, idx in enumerate(idxs):
                print(f"{idx}: {temp_rel_vols[:, i]}")

            ## Analyze changes across each session
            # Get session pairs
            pre_ids = list(range(0, len(fov_data["sessions"]) - 1))
            post_ids = list(range(1, len(fov_data["sessions"])))
            ### Create temp variables
            temp_LTP = []
            temp_LTD = []
            temp_new = []
            temp_elim = []
            for pre, post in zip(pre_ids, post_ids):
                # First get the dynamics
                print(f"{pre}  {post}")
                _, new, elim = plasticity.calculate_spine_dynamics(
                    spine_flag_list=[curr_flags[pre], curr_flags[post]],
                    spine_positions_list=[curr_positions[pre], curr_positions[post]],
                    spine_groupings_list=[curr_groupings[pre], curr_groupings[post]],
                )

                # Append values
                temp_new.append(new[-1])
                temp_elim.append(elim[-1])

                ## Temp variables for each dendrite in FOV
                frac_ltp = []
                frac_ltd = []
                # Iterate through each grouping to get fraction LTP and LTD
                for pre_g, post_g in zip(curr_groupings[pre], curr_groupings[post]):
                    vol_list = [curr_volumes[pre][pre_g], curr_volumes[post][post_g]]
                    pre_flags = [curr_flags[pre][i] for i in pre_g]
                    post_flags = [curr_flags[post][j] for j in post_g]
                    ltp, ltd, _ = plasticity.calculate_fraction_plastic(
                        vol_list,
                        [pre_flags, post_flags],
                        threshold=(0.25, 0.5),
                        exclude="Shaft Spine",
                    )
                    frac_ltp.append(ltp)
                    frac_ltd.append(ltd)

                # Append values
                temp_LTP.append(np.array(frac_ltp))
                temp_LTD.append(np.array(frac_ltd))

            # Store the values
            temp_LTP = np.vstack(temp_LTP)
            temp_LTD = np.vstack(temp_LTD)
            temp_new = np.vstack(temp_new)
            temp_elim = np.vstack(temp_elim)
            if temp_LTP.shape[0] != sessions - 1:
                temp_LTP = pad_array_to_length(temp_LTP, sessions - 1, axis=0)
                temp_LTD = pad_array_to_length(temp_LTD, sessions - 1, axis=0)
                temp_new = pad_array_to_length(temp_new, sessions - 1, axis=0)
                temp_elim = pad_array_to_length(temp_elim, sessions - 1, axis=0)

            fraction_LTP.append(np.nanmean(temp_LTP, axis=1).reshape(-1, 1))
            fraction_LTD.append(np.nanmean(temp_LTD, axis=1).reshape(-1, 1))
            fraction_new.append(np.nanmean(temp_new, axis=1).reshape(-1, 1))
            fraction_elim.append(np.nanmean(temp_elim, axis=1).reshape(-1, 1))
            print(np.nanmean(temp_LTP, axis=1).reshape(-1, 1))
            # fraction_LTP.append(temp_LTP)
            # fraction_LTD.append(temp_LTD)
            # fraction_new.append(temp_new)
            # fraction_elim.append(temp_elim)

    # Concatenate all the data together across spines and dendrites
    relative_volumes = np.hstack(relative_volumes)
    fraction_LTP = np.hstack(fraction_LTP)
    fraction_LTD = np.hstack(fraction_LTD)
    fraction_new = np.hstack(fraction_new)
    fraction_elim = np.hstack(fraction_elim)

    output_dict = {
        "mouse_id": mouse_list,
        "relative_volumes": relative_volumes,
        "fraction_LTP": fraction_LTP,
        "fraction_LTD": fraction_LTD,
    }

    # Save section
    if save:
        save_path = r"G:\Spine_Project_Data\Chen_2015"
        fname = os.path.join(save_path, f"{fov_type}_{training}_EGFP_data")
        save_pickle(fname, output_dict, save_path)

    return output_dict


def load_EGFP_data(mouse_id, fov_type):
    """Helper function to load organize EGFP data"""
    initial_path = r"G:\Spine_Project_Data"

    data_path = os.path.join(initial_path, mouse_id, "structural_data")
    FOVs = next(os.walk(data_path))[1]
    FOVs = [x for x in FOVs if fov_type in x]

    mouse_data = {}
    for FOV in FOVs:
        FOV_path = os.path.join(data_path, FOV)
        fnames = next(os.walk(FOV_path))[2]
        fname = [x for x in fnames if "structural_data" in x][0]
        data = load_pickle([fname], path=FOV_path)[0]
        mouse_data[FOV] = data

    return mouse_data
