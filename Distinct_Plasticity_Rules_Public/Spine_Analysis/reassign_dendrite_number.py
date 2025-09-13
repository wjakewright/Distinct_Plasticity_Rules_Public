from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis import spine_utilities as s_utils
from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.spine_activity_pipeline import (
    save_output,
)
import os

import numpy as np


def reassign_dendrite_number(mouse_list, sessions, fov_type):
    """Function to reasign dendrite numbers"""
    for mouse in mouse_list:

        for session in sessions:
            print(session)
            datasets = s_utils.load_spine_datasets(mouse, [session], fov_type)

            for FOV, dataset in datasets.items():
                print(FOV)
                spine_groupings = dataset[session]["spine_groupings"]

                FOV_load = FOV.split("_")[0]
                analyzed_data = s_utils.load_analyzed_datasets(
                    session=session, mouse=mouse, fov=FOV_load, fov_type=fov_type
                )

                # Initialize new dendrite number
                dendrite_ids = [None for i in analyzed_data["dendrite_number"]]
                for i, grouping in enumerate(spine_groupings):
                    for spine in grouping:
                        dendrite_ids[spine] = f"{mouse}_{FOV}_{i+1}"

                analyzed_data["dendrite_ids"] = dendrite_ids

                save_output(analyzed_data)
