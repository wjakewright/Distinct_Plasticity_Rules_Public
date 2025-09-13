import numpy as np


def join_analyzed_datasets(data_list, repeat_ids=True, save=False):
    """Function to combine analyzed datasets across
    Mice and FOVs

    INPUT PARAMETERS
        data_list - list of analyzed data dictionaries

        save - boolean specifying whether to save the joined
                data or not

        OUTPUT PARAMETERS
            joined_data - dict of the joined data

    """
    # set up output
    joined_data = {}

    ## Store simple attributes
    # joined_data["session"] = data_list[0]["session"]
    joined_data["parameters"] = data_list[0]["parameters"]

    ## Go through other attributes
    for i, data in enumerate(data_list):
        for key, value in data.items():
            if key == "parameters":
                continue
            if key == "session":
                if repeat_ids == True:
                    variable = [value for x in range(len(data["spine_volumes"]))]
                else:
                    variable = value
            elif key == "mouse_id" or key == "FOV":
                if repeat_ids == True:
                    variable = [value for x in range(len(data["spine_volumes"]))]
                else:
                    variable = value
            else:
                variable = value

            # Initialize the attributes if first dataset
            if i == 0:
                joined_data[key] = variable
            else:
                old_var = joined_data[key]
                if type(variable) == np.ndarray:
                    if len(variable.shape) == 1:
                        new_var = np.concatenate((old_var, variable))
                    elif len(variable.shape) == 2:
                        new_var = np.hstack((old_var, variable))
                elif type(variable) == list:
                    new_var = old_var + variable
                # Reset the attribute with new values
                joined_data[key] = new_var

    return joined_data
