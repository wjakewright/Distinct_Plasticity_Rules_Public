import os

from Distinct_Synaptic_Plasticity_Rules.Utilities.save_load_pickle import load_pickle

def load_behavior_data(mouse_list):
    """Function to load behavior data for a group of mice"""
    initial_path = r"G:\Spine_Project_Data"
    # Set up output
    behavior_data = []
    for mouse in mouse_list:
        behavior_path = os.path.join(initial_path, mouse, "behavior")
        fname = f"{mouse}_all_lever_data"
        fname = os.path.join(behavior_path, fname)
        data = load_pickle([fname])[0]
        behavior_data.append(data)
    
    return behavior_data