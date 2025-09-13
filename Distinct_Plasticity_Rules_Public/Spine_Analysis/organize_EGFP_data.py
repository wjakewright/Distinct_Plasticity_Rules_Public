import os

import numpy as np

from Distinct_Synaptic_Plasticity_Rules.Utilities.save_load_pickle import (
    save_pickle,
    load_pickle,
)


def organize_EGFP_data(mouse_id, FOV_type="apical", save=True):
    """Function to organize the volume related data for Simon's old EGFP
    data

    INPUT PARAMTERS
        mouse_id - str specifying the mouse to analyze

        FOV_type - str specyfing what type of FOV to analyze

        save - boolean specifying whether to save the data or not


    """
    print(f"-- Organizing Mouse {mouse_id}")

    # Setup the paths to load the data from
    initial_path = r"G:\Spine_Project_Data"
    mouse_path = os.path.join(initial_path, mouse_id)
    imaging_path = os.path.join(mouse_path, "imaging")

    # Identify the FOVs
    FOVs = next(os.walk(imaging_path))[1]
    FOVs = [x for x in FOVs if "FOV" in x]
    FOVs = [x for x in FOVs if FOV_type in x]

    # Process each FOV seperately
    for FOV in FOVs:
        print(f"---- {FOV}")
        FOV_path = os.path.join(imaging_path, FOV)
        # Get the different imaging days
        sessions = next(os.walk(FOV_path))[1]
        sessions.sort(key=natural_keys)

        # Setup the temporary variables
        sess_names = []
        spine_flags = []
        spine_volumes = []
        spine_groupings = []
        spine_positions = []

        # Go through each session now
        for session in sessions:
            ## Load the appropriate file
            session_path = os.path.join(FOV_path, session)
            fnames = next(os.walk(session_path))[2]
            fnames = [x for x in fnames if "structural_data" in x][0]
            fname = os.path.join(session_path, fnames)
            data = load_pickle([fname])[0]
            ## Grab relevant data
            flags = data.ROI_flags["Spine"]
            volumes = np.array(data.spine_volume)
            positions = np.array(data.ROI_positions["Spine"])
            groupings = data.parameters["Spine Groupings"]
            if len(groupings) == 0:
                groupings = [list(range(len(volumes)))]

            ## Store data
            sess_names.append(session)
            spine_flags.append(flags)
            spine_volumes.append(volumes)
            spine_positions.append(positions)
            spine_groupings.append(groupings)

        # Organize data into dictionary
        output_dict = {
            "mouse_id": mouse_id,
            "FOV": FOV,
            "sessions": sess_names,
            "spine_flags": spine_flags,
            "spine_volumes": spine_volumes,
            "spine_positions": spine_positions,
            "spine_groupings": spine_groupings,
        }

        # Save section
        if save:
            # Setup save path
            save_path = os.path.join(mouse_path, "structural_data", FOV)
            if not os.path.isdir(save_path):
                os.makedirs(save_path)
            # Make file name and save
            save_name = f"{mouse_id}_{FOV}_structural_data"
            save_pickle(save_name, output_dict, save_path)


import re


def atoi(text):
    return int(text) if text.isdigit() else text


def natural_keys(text):
    return [atoi(c) for c in re.split(r"(\d+)", text)]
