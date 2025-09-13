import os

import numpy as np
import scipy.signal as sysignal
import matplotlib.pyplot as plt
import scipy.stats as stats
from sklearn.preprocessing import MinMaxScaler

from Distinct_Synaptic_Plasticity_Rules.Utilities import data_utilities as d_utils
from Distinct_Synaptic_Plasticity_Rules.Plotting.plot_mean_activity_traces import (
    plot_mean_activity_traces,
)
from Distinct_Synaptic_Plasticity_Rules.Plotting.plot_histogram import plot_histogram
from Distinct_Synaptic_Plasticity_Rules.Spine_Analysis.spine_utilities import (
    load_spine_datasets,
)
from Distinct_Synaptic_Plasticity_Rules.Utilities.activity_timestamps import (
    get_activity_timestamps,
)

from Distinct_Synaptic_Plasticity_Rules.Plotting.plot_box_plot import plot_box_plot

import seaborn as sns

sns.set_style("ticks")


def get_dendrite_kinetics(
    apical_mice, basal_mice, session="Early", save=False, save_path=None
):
    """"""

    apical_traces = []
    apical_taus = []
    avg_apical_taus = []
    basal_traces = []
    basal_taus = []
    avg_basal_taus = []
    for mouse in apical_mice:
        print(f"- Analyzing {mouse}")
        # Load the data
        datasets = load_spine_datasets(mouse, [session], "apical")

        # Analyze each FOV seperately
        for FOV, dataset in datasets.items():
            print(f"--- {FOV}")
            data = dataset[session]

            # Pull the relevant data
            spine_groupings = data["spine_groupings"]
            sampling_rate = int(data["imaging_parameters"]["Sampling Rate"])

            DISTANCE = 0.5 * sampling_rate
            # Dendrite Activity
            dendrite_activity = data["dendrite_calcium_activity"]
            dendrite_dFoF = data["dendrite_calcium_processed_dFoF"]
            activity_window = (-1, 2)

            for grouping in spine_groupings:
                dend_activity = dendrite_activity[:, grouping[0]]
                dend_dFoF = dendrite_dFoF[:, grouping[0]]

                dend_events = get_activity_timestamps(dend_activity)
                dend_events = [x[0] for x in dend_events]

                dend_traces, _ = d_utils.get_trace_mean_sem(
                    dend_dFoF.reshape(-1, 1),
                    ["Dend"],
                    dend_events,
                    window=activity_window,
                    sampling_rate=sampling_rate,
                )
                dend_traces = dend_traces["Dend"]

                dend_taus = np.zeros(dend_traces.shape[1])

                for event in range(dend_traces.shape[1]):
                    d_trace = dend_traces[:, event]
                    d_smooth = sysignal.savgol_filter(d_trace, 15, 3)
                    # Find peaks
                    d_med = np.nanmedian(d_smooth)
                    d_std = np.nanstd(d_smooth)
                    d_height = d_med + d_std

                    d_peaks, d_props = sysignal.find_peaks(
                        d_smooth,
                        height=d_height,
                        distance=DISTANCE,
                    )

                    d_amps = d_props["peak_heights"]
                    try:
                        d_max_amp = np.max(d_amps)
                        d_max_peak = d_peaks[np.argmax(d_amps)]
                    except ValueError:
                        d_max_amp = np.max(d_smooth)
                        d_max_peak = np.argmax(d_smooth)

                    ## Get traces after peaks
                    d_decay_trace = d_smooth[d_max_peak:]

                    try:
                        d_half_max = np.nonzero(d_decay_trace < 0.5 * d_max_amp)[0][0]
                    except IndexError:
                        d_half_max = len(d_decay_trace)

                    dend_taus[event] = d_half_max

                apical_traces.append(dend_traces)
                apical_taus.append(dend_taus)
                avg_apical_taus.append(np.nanmean(dend_taus))

    for mouse in basal_mice:
        print(f"- Analyzing {mouse}")
        # Load the data
        datasets = load_spine_datasets(mouse, [session], "basal")

        # Analyze each FOV seperately
        for FOV, dataset in datasets.items():
            print(f"--- {FOV}")
            data = dataset[session]

            # Pull the relevant data
            spine_groupings = data["spine_groupings"]
            sampling_rate = int(data["imaging_parameters"]["Sampling Rate"])
            # Dendrite Activity
            dendrite_activity = data["dendrite_calcium_activity"]
            dendrite_dFoF = data["dendrite_calcium_processed_dFoF"]
            activity_window = (-1, 2)

            for grouping in spine_groupings:
                dend_activity = dendrite_activity[:, grouping[0]]
                dend_dFoF = dendrite_dFoF[:, grouping[0]]

                dend_events = get_activity_timestamps(dend_activity)
                dend_events = [x[0] for x in dend_events]

                dend_traces, _ = d_utils.get_trace_mean_sem(
                    dend_dFoF.reshape(-1, 1),
                    ["Dend"],
                    dend_events,
                    window=activity_window,
                    sampling_rate=sampling_rate,
                )
                dend_traces = dend_traces["Dend"]

                dend_taus = np.zeros(dend_traces.shape[1])

                for event in range(dend_traces.shape[1]):
                    d_trace = dend_traces[:, event]
                    d_smooth = sysignal.savgol_filter(d_trace, 15, 3)
                    # Find peaks
                    d_med = np.nanmedian(d_smooth)
                    d_std = np.nanstd(d_smooth)
                    d_height = d_med + d_std

                    d_peaks, d_props = sysignal.find_peaks(
                        d_smooth,
                        height=d_height,
                        distance=DISTANCE,
                    )

                    d_amps = d_props["peak_heights"]
                    try:
                        d_max_amp = np.max(d_amps)
                        d_max_peak = d_peaks[np.argmax(d_amps)]
                    except ValueError:
                        d_max_amp = np.max(d_smooth)
                        d_max_peak = np.argmax(d_smooth)

                    ## Get traces after peaks
                    d_decay_trace = d_smooth[d_max_peak:]

                    try:
                        d_half_max = np.nonzero(d_decay_trace < 0.5 * d_max_amp)[0][0]
                    except IndexError:
                        d_half_max = len(d_decay_trace)

                    dend_taus[event] = d_half_max

                basal_traces.append(dend_traces)
                basal_taus.append(dend_taus)
                avg_basal_taus.append(np.nanmean(dend_taus))

    apical_scaler = MinMaxScaler()
    basal_scaler = MinMaxScaler()
    apical_traces = np.hstack(apical_traces)
    apical_taus = np.concatenate(apical_taus)
    basal_traces = np.hstack(basal_traces)
    basal_taus = np.concatenate(basal_taus)

    avg_apical_taus = np.array(avg_apical_taus)
    avg_basal_taus = np.array(avg_basal_taus)

    apical_traces = apical_scaler.fit_transform(apical_traces)
    basal_traces = basal_scaler.fit_transform(basal_traces)

    apical_taus = apical_taus / sampling_rate
    basal_taus = basal_taus / sampling_rate

    apical_means = np.nanmean(apical_traces, axis=1)
    apical_sems = stats.sem(apical_traces, axis=1, nan_policy="omit")

    basal_means = np.nanmean(basal_traces, axis=1)
    basal_sems = stats.sem(basal_traces, axis=1, nan_policy="omit")

    fig, axes = plt.subplot_mosaic(
        """
        ABCD
        """,
        figsize=(10, 4),
    )

    plot_mean_activity_traces(
        means=[apical_means, basal_means],
        sems=[apical_sems, basal_sems],
        group_names=["Apical", "Basal"],
        sampling_rate=sampling_rate,
        activity_window=(-1, 2),
        colors=["goldenrod", "mediumseagreen"],
        ytitle="dFoF",
        ylim=None,
        axis_width=1.5,
        minor_ticks=None,
        tick_len=3,
        ax=axes["A"],
        save=False,
        save_path=None,
    )
    plot_histogram(
        data=apical_taus,
        bins=30,
        stat="probability",
        avlines=[np.nanmedian(apical_taus)],
        title=None,
        xtitle=None,
        xlim=(0, 2),
        figsize=(5, 5),
        color="goldenrod",
        log_scale=False,
        alpha=0.4,
        axis_width=1,
        minor_ticks=None,
        tick_len=3,
        ax=axes["B"],
        save=False,
        save_path=None,
    )
    plot_histogram(
        data=basal_taus,
        bins=30,
        stat="probability",
        avlines=[np.nanmedian(basal_taus)],
        title=None,
        xtitle=None,
        xlim=(0, 2),
        figsize=(5, 5),
        color="mediumseagreen",
        log_scale=False,
        alpha=0.4,
        axis_width=1,
        minor_ticks=None,
        tick_len=3,
        ax=axes["C"],
        save=False,
        save_path=None,
    )

    # apical activity rate
    plot_box_plot(
        data_dict={"Apical": avg_apical_taus, "Basal": avg_basal_taus},
        figsize=(2, 2),
        title=None,
        xtitle=None,
        ytitle="Decay tau (s)",
        ylim=(0, None),
        b_colors=["goldenrod", "mediumseagreen"],
        b_edgecolors="black",
        b_err_colors="black",
        m_color="black",
        m_width=1.5,
        b_width=0.5,
        b_linewidth=1.5,
        b_alpha=0.9,
        b_err_alpha=1,
        whisker_lim=None,
        whisk_width=1.5,
        outliers=False,
        showmeans=True,
        axis_width=1.5,
        minor_ticks="y",
        tick_len=3,
        ax=axes["D"],
        save=False,
        save_path=None,
    )

    fig.tight_layout()

    print(np.nanmedian(apical_taus))
    print(np.nanstd(apical_taus))
    print(np.nanmedian(basal_taus))
    print(np.nanstd(basal_taus))

    t, p = stats.mannwhitneyu(
        avg_apical_taus[~np.isnan(avg_apical_taus)],
        avg_basal_taus[~np.isnan(avg_basal_taus)],
    )

    print(f"T = {t}  P = {p}")

    # Save section
    if save:
        if save_path is None:
            save_path = r"C:\Users\Jake\Desktop\Figures"

        fname = os.path.join(save_path, "Dendrite_taus")
        fig.savefig(fname + ".pdf")
        fig.savefig(fname + ".svg")
