import multiprocessing
import os

import numpy as np

from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.coactivity_functions import (
    calculate_coactivity,
)
from Distinct_Synaptic_Plasticity_Rules.Utilities.data_utilities import (
    shuffle_binary_chunks,
)


def shuffle_coactivity(trace_1, trace_2, iteration):
    """Function to handle calculating shuffle coactivity"""
    shuff_1 = shuffle_binary_chunks(trace_1)
    shuff_2 = shuffle_binary_chunks(trace_2)

    shuff_rate = calculate_coactivity(shuff_1, shuff_2, 60)

    return shuff_rate


if __name__ == "__main__":
    # Path to array data
    path = r"C:\Users\Jake\Desktop\python_code\Distinct_Plasticity_Rules\Distinct_Plasticity_Rules\Spine_Analysis"
    # Setup how many iterations
    iterations = 500
    # Load traces
    trace_1 = np.load("trace_1.npy")
    trace_2 = np.load("trace_2.npy")
    # Make the inputs lists
    iter = [i for i in range(iterations)]
    trace_1_list = [trace_1 for _ in range(iterations)]
    trace_2_list = [trace_2 for _ in range(iterations)]
    # Set up processing pools
    pool = multiprocessing.Pool(processes=6)
    outputs = pool.starmap(shuffle_coactivity, zip(trace_1_list, trace_2_list, iter))
    outputs = np.array(outputs)
    np.save("shuff_coactivity.npy", outputs)
