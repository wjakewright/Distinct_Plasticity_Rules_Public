import os
from fractions import Fraction

import numpy as np
import scipy.signal as sysignal
from scipy import stats

from Distinct_Synaptic_Plasticity_Rules.Utilities.activity_timestamps import (
    get_activity_timestamps,
    refine_activity_timestamps,
)
from Distinct_Synaptic_Plasticity_Rules.Utilities.save_load_pickle import load_pickle


def quantify_movement_quality(
    mouse_id,
    activity_matrix,
    lever_active,
    lever_force,
    corr_duration=0.5,
    sampling_rate=60,
):
    """Function to assess the quality of movements during specific activity events.
    Compared to the learned movement pattern on the final day of training

    INPUT PARAMETERS
        mouse_id - str specifying the mouse id. Used to pull the relevant learned movement

        activity_matrix - 2d np.array of the binarized activity traces

        lever_active - np.array of the binarized lever activity

        lever_force - np.array of the lever force smoothed

        corr_duration - float specifying how long (sec) of the movements to correlate

        sampling_rate - int or float specifying the imaging rate

    OUTPUT PARAMETERS
        active_movements - list of 2d arrays containing all the movements and roi is
                            active during (rows for each movement)

        movement_correlation - np.array of the median correlation of all movements with the
                                learned movement pattern for each ROI

        movement_reliability - np.array of the the fraction of movements an roi is
                                active during

        movement_specificity - np.array of the fraction of activity events that occur
                                during movements

        learned_movement_resample - np.array of the LMP resampled to the imaging rate

    """
    # Constants
    EXPANSION = int(0.5 * sampling_rate)

    # Load the learned movement pattern
    initial_path = r"G:\Spine_Project_Data"
    behavior_path = os.path.join(initial_path, mouse_id, "behavior")
    day_range = [-1, -2, -3, -4]
    learned_movements = []
    for day in day_range:
        b_day = sorted(x[0] for x in os.walk(behavior_path))[day]
        load_path = os.path.join(behavior_path, b_day)
        fnames = next(os.walk(load_path))[2]
        fname = [x for x in fnames if "summarized_lever_data" in x]
        learned_file = load_pickle(fname, load_path)[0]
        l_movement = np.nanmean(learned_file["corr_matrix"], axis=0)
        ## Center start of movement to zero
        l_movement = l_movement - l_movement[0]
        learned_movements.append(l_movement)

    learned_movement = np.nanmean(np.vstack(learned_movements), axis=0)

    # Downsample the learned movement to match imaging rate
    frac = Fraction(sampling_rate / 1000).limit_denominator()
    n = frac.numerator
    d = frac.denominator
    learned_move_resample = sysignal.resample_poly(learned_movement, n, d)
    # Truncate to the specified correlation duration
    corr_interval = int(corr_duration * sampling_rate)
    learned_move_resample = learned_move_resample[:corr_interval]

    # Expand movement intervals
    expansion_const = np.ones(EXPANSION, dtype=int)
    npad = len(expansion_const) - 1
    lever_active_padded = np.pad(
        lever_active, (npad // 2, npad - npad // 2), mode="constant"
    )
    exp_lever_active = (
        np.convolve(lever_active_padded, expansion_const, "valid")
        .astype(bool)
        .astype(int)
    )

    # Get the onsets and offests of the movements and expanded movements
    movement_epochs = get_activity_timestamps(lever_active)
    exp_movement_epochs = get_activity_timestamps(exp_lever_active)
    # Refine the onsets and offsets
    movement_epochs = refine_activity_timestamps(
        movement_epochs, (0, corr_duration), activity_matrix.shape[0], sampling_rate
    )
    exp_movement_epochs = refine_activity_timestamps(
        exp_movement_epochs, (0, corr_duration), activity_matrix.shape[0], sampling_rate
    )

    # Assess movements for each ROI
    active_movements = []
    LMP_correlation = []
    movement_reliability = []
    movement_specificity = []

    # Iterate through each roi
    for i in range(activity_matrix.shape[1]):
        active_trace = activity_matrix[:, i]
        # Skip if roi is inactive
        if not np.nansum(active_trace):
            active_movements.append(np.zeros(corr_interval).reshape(1, -1) * np.nan)
            LMP_correlation.append(np.nan)
            movement_reliability.append(np.nan)
            movement_specificity.append(np.nan)
            continue
        # Get all the movements roi is active during
        a_movements = []
        for movement in movement_epochs:
            # Search an expanded movement window (~14 frames)
            active_epoch = active_trace[movement[0] - 14 : movement[1] + 14]
            if np.nansum(active_epoch):
                active_move = lever_force[movement[0] : movement[0] + corr_interval]
                active_move = active_move - active_move[0]
                a_movements.append(active_move)

        # Calculate the correlations and reliability
        try:
            ## Organize all the movements into array
            a_movements = np.stack(a_movements, axis=0)
            active_movements.append(a_movements)
            ## Correlate with the LMP
            corrs = []
            for m in range(a_movements.shape[0]):
                corr = stats.pearsonr(learned_move_resample, a_movements[m, :])[0]
                corrs.append(corr)
            move_corr = np.nanmedian(corrs)
            LMP_correlation.append(move_corr)
            ## Calculate movement reliability
            move_reliability = a_movements.shape[0] / len(movement_epochs)
            movement_reliability.append(move_reliability)
        # Handle exceptions when there are no active movements
        except ValueError:
            active_movements.append(np.zeros(corr_interval).reshape(1, -1) * np.nan)
            LMP_correlation.append(np.nan)
            movement_reliability.append(0)

        # Assess movement specificity
        ## Get roi activity onset offest
        activity_epochs = get_activity_timestamps(active_trace)
        active_move_events = 0
        for event in activity_epochs:
            if np.nansum(lever_active[event[0] : event[1]]):
                active_move_events += 1
        try:
            move_specificity = active_move_events / len(activity_epochs)
            movement_specificity.append(move_specificity)
        except ZeroDivisionError:
            movement_specificity.append(0)

    # Convert outputs to arrays
    LMP_correlation = np.array(LMP_correlation)
    movement_reliability = np.array(movement_reliability)
    movement_specificity = np.array(movement_specificity)

    # # Duplicate learned movement pattern for each roi
    # learned_movement_pattern = np.title(
    #     learned_move_resample, (len(LMP_correlation), 1)
    # ).T

    return (
        active_movements,
        LMP_correlation,
        movement_reliability,
        movement_specificity,
        learned_move_resample,
    )


def correlate_spine_dendrite_movements(matrix_list_1, matrix_list_2, avg=False):
    """Helper function to correlate the movements associated between
    spines and dendrites

    INPUT PARAMETERS
        matrix_list_1 - list of 2d arrays containing movements (mvmt x time)
                        for spines

        matrix_list_2 - list of 2d arrays containing movements (mvmt x time)
                        for dendrites

    OUTPUT PARAMETERS
        movement_correlations - 1d array of the median movement correlations
                                for each spine-dendrite pair

    """
    LENGTH = len(matrix_list_1[0])
    # Set up output
    movement_correlations = np.zeros(len(matrix_list_1)) * np.nan

    # iterate through each spine dendrite pair

    for i, (s_m, d_m) in enumerate(zip(matrix_list_1, matrix_list_2)):
        if avg is False:
            m_corr = correlate_2d_matrices(s_m, d_m, LENGTH)
        else:
            avg_s = np.nanmean(s_m, axis=0)
            avg_d = np.nanmean(d_m, axis=0)
            try:
                m_corr = stats.pearsonr(avg_s, avg_d)[0]
            except ValueError:
                ## Throws value error if spine isn't active during mvmts
                m_corr = np.nan

        movement_correlations[i] = m_corr

    return movement_correlations


def correlate_2d_matrices(A, B, length):
    """Helper function to perform pairwise correlations between rows
    of two 2d arrays. This is a vectorized approach for faster run time

    INPUT PARAMETERS
        A - np.array of movement matrix of the first session

        B - np.array of movement matrix fo the second session

    OUTPUT PARAMETER
        across_corr - float of the median pairwise correlation for all movements
                      in session A with those of session B

    """
    # Transpose movement rows to columns
    A = A[:, :length]
    B = B[:, :length]
    A = A.T
    B = B.T

    # Get number of rows in either A or B (should be same)
    n = B.shape[0]
    # Store column-wise in A and B
    sA = A.sum(axis=0)
    sB = B.sum(axis=0)

    # Vectorize and broadcast the A and B
    p1 = n * np.dot(B.T, A)
    p2 = sA * sB[:, None]
    p3 = n * ((B**2).sum(axis=0)) - (sB**2)
    p4 = n * ((A**2).sum(axis=0)) - (sA**2)

    # Compute pairwise Pearsons Correlation Coefficient as 2D array
    pcorr = (p1 - p2) / np.sqrt(p4 * p3[:, None])

    across_corr = np.nanmedian(pcorr)

    return across_corr
