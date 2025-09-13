import subprocess
import itertools

import numpy as np
import pandas as pd
import pingouin as pg
from scipy import stats
import scikit_posthocs as sp
from statsmodels.stats.multitest import multipletests


def kruskal_wallis_test(data_dict, post_method, adj_method):
    """Function to perform a Kruskal-Wallis test with different posthoc tests

    INPUT PARAMETERS
        data_dict - dict of data to be analyzed. Each item is a different group.
                    Keys are group names, and values represent the data points

        method - str indicating the posthoc test to be performed. See
                statsmodels.stats.multitests for available methods

    """
    # Perform the Kruskal-Wallis Test
    ## Put data into an array format
    data_array = list(data_dict.values())
    f_stat, kruskal_p = stats.kruskal(*data_array, nan_policy="omit")

    # Perform multiple comparisons
    combos = list(itertools.combinations(data_dict.keys(), 2))
    nan_data_array = [x[~np.isnan(x)] for x in data_array]
    if post_method == "Dunn":
        pval_df = sp.posthoc_dunn(nan_data_array, p_adjust=adj_method).to_numpy()
    elif post_method == "Conover":
        pval_df = sp.posthoc_conover(nan_data_array, p_adjust=adj_method).to_numpy()
    test_performed = [f"{c[0]} vs {c[1]}" for c in combos]
    p_combos = list(itertools.combinations(list(range(pval_df.shape[0])), 2))
    adj_pvals = [pval_df[c[0], c[1]] for c in p_combos]

    results_dict = {
        "comparison": test_performed,
        "adjusted p-vals": adj_pvals,
    }

    results_df = pd.DataFrame.from_dict(results_dict)
    results_df.update(results_df[["adjusted p-vals"]].applymap("{:.4E}".format))

    # results_table = tabulate(results_dict, headers="keys", tablefmt="fancy_grid")
    results_table = results_df

    return f_stat, kruskal_p, results_table


def ANOVA_2way_mixed_posthoc(
    data_dict, method, rm_vals=None, compare_type="between", test_type="parametric"
):
    """Function to perform a repeated measures two-way anova with specified posthoc
    tests

    INPUT PARAMETERS
        data_dict - dictionary with each key representing a group that contains a
                    2d array with the data. Each column represents the roi, while
                    rows represent the repeated measures

        method - str specifying the posthoc test to be performed

        rm_vals - list or array containing the values for the repeated measure
                  values. (e.g, 5,10, 15 um). If none, index will be used as the labels

        compare_type - what type of comparisons you wish to perform posthoc. Options
                        are 'between' to compare between groups at each rm, 'within'
                        to compare within groups across rm values, and 'both' which
                        makes all possible comparisons

    """
    groups = list(data_dict.keys())
    # Set up rm_vals
    data_len = list(data_dict.values())[0].shape[0]
    if rm_vals is None:
        rm_vals = list(range(data_len))
    elif len(rm_vals) != data_len:
        print("Inputed RM Values does not match data!!")
        rm_vals = list(range(data_len))

    # Organize the data in the appropriate format
    dfs = []
    sub_count = 1
    for key, value in data_dict.items():
        for v in range(value.shape[1]):
            data = value[:, v]
            g = [key for x in range(len(data))]
            sub = [sub_count for x in range(len(data))]
            temp_dict = {"subject": sub, "data": data, "group": g, "rm_val": rm_vals}
            temp_df = pd.DataFrame(temp_dict)
            dfs.append(temp_df.dropna(axis=0))
            sub_count = sub_count + 1
    test_df = pd.concat(dfs)

    test_df.reset_index(inplace=True, drop=True)

    # Perform the mixed ANOVA
    two_way_mixed_anova = pg.mixed_anova(
        data=test_df, dv="data", between="group", within="rm_val", subject="subject"
    )
    # two_way_mixed_anova = two_way_mixed_anova.to_dict("list")
    # two_way_mixed_anova = tabulate(
    #    two_way_mixed_anova, headers="keys", tablefmt="fancy_grid"
    # )

    # Perform the posthoc tests
    ## Between group comparisions
    if compare_type == "between":
        ## Get combinations of test
        combos = list(itertools.combinations(groups, 2))
        test_performed = []
        rm_point = []
        t_vals = []
        raw_pvals = []
        for combo in combos:
            for rm in rm_vals:
                ## Kep track of comparisons being made
                test_performed.append(combo[0] + " vs. " + combo[1])
                rm_point.append(rm)
                ## Get the data for the groups
                data1 = test_df[
                    (test_df["group"] == combo[0]) & (test_df["rm_val"] == rm)
                ]
                data2 = test_df[
                    (test_df["group"] == combo[1]) & (test_df["rm_val"] == rm)
                ]
                data1 = np.array(data1["data"])
                data2 = np.array(data2["data"])
                ## Perform the t-tests
                if test_type == "parametric":
                    t, p = stats.ttest_ind(data1, data2)
                elif test_type == "nonparametric":
                    t, p = stats.mannwhitneyu(data1, data2)
                t_vals.append(t)
                raw_pvals.append(p)

        ## Correct multiple comparisons
        raw_pvals = np.nan_to_num(raw_pvals, nan=1)
        _, adj_pvals, _, alpha_corrected = multipletests(
            raw_pvals,
            alpha=0.05,
            method=method,
            is_sorted=False,
            returnsorted=False,
        )
        posthoc_dict = {
            "posthoc comparison": test_performed,
            "within point": rm_point,
            "t stat": t_vals,
            "raw p-vals": np.array(raw_pvals),
            "adjusted p-vals": adj_pvals,
        }
        # posthoc_table = tabulate(posthoc_dict, headers="keys", tablefmt="fancy_grid")
        posthoc_table = pd.DataFrame.from_dict(posthoc_dict)
        try:
            two_way_mixed_anova.drop(
                columns=["sphericity", "W-spher", "p-spher", "p-GG-corr"], inplace=True
            )
        except KeyError:
            pass

        # Format outputs
        two_way_mixed_anova.update(two_way_mixed_anova[["SS"]].applymap("{:.4}".format))
        two_way_mixed_anova.update(two_way_mixed_anova[["MS"]].applymap("{:.4}".format))
        two_way_mixed_anova.update(two_way_mixed_anova[["F"]].applymap("{:.4}".format))
        two_way_mixed_anova.update(
            two_way_mixed_anova[["p-unc"]].applymap("{:.3E}".format)
        )
        two_way_mixed_anova.update(
            two_way_mixed_anova[["np2"]].applymap("{:.4}".format)
        )
        two_way_mixed_anova.update(
            two_way_mixed_anova[["eps"]].applymap("{:.4}".format)
        )

        posthoc_table.update(posthoc_table[["t stat"]].applymap("{:.4}".format))
        posthoc_table.update(posthoc_table[["raw p-vals"]].applymap("{:.3E}".format))
        posthoc_table.update(
            posthoc_table[["adjusted p-vals"]].applymap("{:.3E}".format)
        )

    return two_way_mixed_anova, posthoc_dict, posthoc_table


def one_way_ART(data_dict, random_dict, post_method="fdr_bh"):
    """Fuction to perform one-way aligned rank transform statistics
    for comparison across groups (e.g., t-test or one-way ANOVA like).
    Takes additional random effect parameter to control for (e.g., animal id).
    Equivalent to a non-parametric mixed effects model

    INPUT PARAMETERS
        data_dict - dict of data to be analyzed. Each item is a different group
                    Keys are group names, and values represent data points

        random_dict - dict containing the random variable corresponding to each
                        data sample. Keys are the same group names

    OUTPUT PARAMETERS
        t_stat - float of the t-stat from the mixed effects model test

        p_val - float of the p-val from the mixed effects model test

        results_df - pd.Dataframe of the posthoc test results

    """
    # Organize the data into a DataFrame
    ## Convert from dictionaries
    data_df = pd.DataFrame(dict([(k, pd.Series(v)) for k, v in data_dict.items()]))
    rand_df = pd.DataFrame(dict([(k, pd.Series(v)) for k, v in random_dict.items()]))
    ## Linearize the data into columnes
    data_df = pd.melt(
        data_df, value_vars=data_dict.keys(), var_name="Group", value_name="Data"
    )
    rand_df = pd.melt(
        rand_df, value_vars=random_dict.keys(), var_name="Group", value_name="Rand_Var"
    )
    ## Merge the random variable into the data dict
    data_df["Rand_Var"] = rand_df["Rand_Var"]
    ## Hot code the group values
    map_dict = {}
    codes = list(range(len(data_dict.keys())))
    for i, key in enumerate(data_dict.keys()):
        map_dict[key] = codes[i]
    data_df = data_df.assign(Group_Coded=data_df["Group"].map(map_dict))
    data_df = data_df.dropna(axis=0, how="any")

    # Store the dataframe to be read by R
    data_df.to_csv(
        "C:\\Users\\Jake\\Desktop\\python_code\\Distinct_Synaptic_Plasticity_Rules\\Distinct_Synaptic_Plasticity_Rules\\Utilities\\one_way_ART_input.csv"
    )
    # Run ART through R
    cmd = r"C:\Users\Jake\AppData\Local\Programs\R\R-4.4.0\bin\Rscript"
    subprocess.run(
        [
            cmd,
            r"C:\Users\Jake\Desktop\python_code\Distinct_Synaptic_Plasticity_Rules\Distinct_Synaptic_Plasticity_Rules\Utilities\one_way_ART.r",
        ],
        capture_output=False,
    )

    # Read back in the result
    anova_df = pd.read_csv(
        "C:\\Users\\Jake\\Desktop\\python_code\\Distinct_Synaptic_Plasticity_Rules\\Distinct_Synaptic_Plasticity_Rules\\Utilities\\one_way_ART_anova.csv"
    )

    # Grab relevant values
    t_stat = anova_df.iloc[0]["F"]
    p_val = anova_df.iloc[0]["Pr(>F)"]

    if p_val > 0.05:
        results_dict = {
            "comparison": [np.nan],
            "t stat": [np.nan],
            "raw p-vals": [np.nan],
            "adjusted p-vals": [np.nan],
        }
        results_df = pd.DataFrame.from_dict(results_dict)
        return t_stat, p_val, results_df

    # Perform the posthocs
    combos = list(itertools.combinations(data_dict.keys(), 2))
    test_performed = []
    t_vals = []
    raw_pvals = []
    for combo in combos:
        test_performed.append(combo[0] + " vs. " + combo[1])
        combo_1_data = data_dict[combo[0]]
        combo_2_data = data_dict[combo[1]]
        t, p = stats.mannwhitneyu(
            combo_1_data[~np.isnan(combo_1_data)], combo_2_data[~np.isnan(combo_2_data)]
        )
        t_vals.append(t)
        raw_pvals.append(p)
    # Perform corrections
    _, adj_pvals, _, alpha_corrected = multipletests(
        raw_pvals,
        alpha=0.05,
        method=post_method,
        is_sorted=False,
        returnsorted=False,
    )
    results_dict = {
        "comparison": test_performed,
        "t stat": t_vals,
        "raw p-vals": raw_pvals,
        "adjusted p-vals": adj_pvals,
    }
    results_df = pd.DataFrame.from_dict(results_dict)
    results_df.update(results_df[["raw p-vals"]].applymap("{:.4E}".format))
    results_df.update(results_df[["adjusted p-vals"]].applymap("{:.4E}".format))

    return t_stat, p_val, results_df


def two_way_RM_ART(data_dict, random_dict, rm_vals=None, post_method="fdr_bh"):
    """Function to perform a aligned rank transform corrected linear mixed-effect model
    test between groups across different time points (e.g., 2-way RM ANOVA like)

    INPUT PARAMETERS
        data_dict - dictionary with each key representing a group that contains
                    a 2d array with the data. Each column represents each sample,
                    while rows represent the repeated measures

        random_dict - dictionary with a list or 1d array of the random variable values
                    for each sample in each group

        rm_vals - list or array containing the values of the repeated measures
                (e.g., 5, 10, 15um). If none, index will be used as labels

    OUTPUT PARAMETERS
        anova_df - DataFrame witht the anova results of the model

        posthoc_df - DataFrame with the results of the posthoc tests

    """
    groups = list(data_dict.keys())
    # Set up the RM_Vals
    data_len = list(data_dict.values())[0].shape[0]
    if rm_vals is None:
        rm_vals = list(range(data_len))
    elif len(rm_vals) != data_len:
        print("Inputed RM Values do not match data!!")
        rm_vals = list(range(data_len))
    rm_vals = np.array(rm_vals).astype(int)

    # Organize data into the appropriate format
    dfs = []
    sub_count = 1
    for key, value in data_dict.items():
        for v in range(value.shape[1]):
            data = value[:, v]
            random_val = random_dict[key][v]
            g = [key for x in range(len(data))]
            s = [sub_count for x in range(len(data))]
            rm = [random_val for x in range(len(data))]
            temp_dict = {
                "Rand_Var": rm,
                "Data": data,
                "Group": g,
                "RM_Vals": rm_vals,
                "ID": s,
            }
            temp_df = pd.DataFrame(temp_dict)
            dfs.append(temp_df)
            sub_count = sub_count + 1
    test_df = pd.concat(dfs)

    # Hot code group values
    map_dict = {}
    codes = list(range(len(data_dict.keys())))
    for i, key in enumerate(data_dict.keys()):
        map_dict[key] = codes[i]
    test_df = test_df.assign(Group_Coded=test_df["Group"].map(map_dict))
    # art_df = test_df.reset_index(inplace=False, drop=True).fillna(0)
    art_df = test_df.reset_index(inplace=False, drop=True).dropna(axis=0, how="any")
    # Store the dataframe to be read by R
    art_df.to_csv(
        "C:\\Users\\Jake\\Desktop\\python_code\\Distinct_Synaptic_Plasticity_Rules\\Distinct_Synaptic_Plasticity_Rules\\Utilities\\two_way_ART_input.csv"
    )
    # Run ART through R
    cmd = r"C:\Users\Jake\AppData\Local\Programs\R\R-4.4.0\bin\Rscript"
    subprocess.run(
        [
            cmd,
            r"C:\Users\Jake\Desktop\python_code\Distinct_Synaptic_Plasticity_Rules\Distinct_Synaptic_Plasticity_Rules\Utilities\two_way_ART.r",
        ],
        capture_output=False,
    )

    # Read back in the result
    anova_df = pd.read_csv(
        "C:\\Users\\Jake\\Desktop\\python_code\\Distinct_Synaptic_Plasticity_Rules\\Distinct_Synaptic_Plasticity_Rules\\Utilities\\two_way_ART_anova.csv"
    )

    # Format the output dataframes
    ## Reformat the anova table
    anova_df.update(anova_df[["F"]].applymap("{:.4}".format))
    anova_df.update(anova_df[["Df.res"]].applymap("{:.4}".format))
    anova_df.update(anova_df[["Pr(>F)"]].applymap("{:.4E}".format))

    ## Get combinations of tests
    combos = list(itertools.combinations(groups, 2))
    test_performed = []
    rm_point = []
    t_vals = []
    raw_pvals = []
    for combo in combos:
        for rm in rm_vals:
            ## Keep track of the comparisions being made
            test_performed.append(combo[0] + " vs. " + combo[1])
            rm_point.append(rm)
            ## Get the data for the groups
            data1 = test_df[(test_df["Group"] == combo[0]) & (test_df["RM_Vals"] == rm)]
            data2 = test_df[(test_df["Group"] == combo[1]) & (test_df["RM_Vals"] == rm)]
            data1 = np.array(data1["Data"])
            data2 = np.array(data2["Data"])
            ## Perform the t-tests
            t, p = stats.mannwhitneyu(data1[~np.isnan(data1)], data2[~np.isnan(data2)])
            t_vals.append(t)
            raw_pvals.append(p)
    ## Correct for multiple comparisons
    _, adj_pvals, _, _ = multipletests(
        raw_pvals,
        alpha=0.05,
        method=post_method,
        is_sorted=False,
        returnsorted=False,
    )
    posthoc_dict = {
        "Comparision": test_performed,
        "RM Value": rm_point,
        "t stat": t_vals,
        "raw p-vals": np.array(raw_pvals),
        "adjusted p-vals": adj_pvals,
    }
    posthoc_df = pd.DataFrame.from_dict(posthoc_dict)
    posthoc_df.update(posthoc_df[["t stat"]].applymap("{:.4}".format))
    posthoc_df.update(posthoc_df[["raw p-vals"]].applymap("{:.3E}".format))
    posthoc_df.update(posthoc_df[["adjusted p-vals"]].applymap("{:.3E}".format))

    return anova_df, posthoc_df


def test_against_chance(real_array, shuff_matrix):
    """Function to test statistical significance against chance distributions

    INPUT PARAMETERS
        real_array - 1d np.array of the real values

        shuff_matrix - 2d np.array of the shuff values. Each row represents
                        a shuff and each column represents each data point

    """
    real_median = np.nanmedian(real_array)
    shuff_medians = np.nanmedian(shuff_matrix, axis=1)
    # Get fraction following null hypothesis
    frac_below = np.nansum(shuff_medians <= real_median) / len(shuff_medians)
    frac_above = np.nansum(shuff_medians >= real_median) / len(shuff_medians)

    return frac_above, frac_below


def corr_boot(x1, y1, x2, y2, iterations=1000):
    ## Remove nan values
    x1_non_nan = np.nonzero(~np.isnan(x1))[0]
    y1_non_nan = np.nonzero(~np.isnan(y1))[0]
    non_nan1 = set(x1_non_nan).intersection(y1_non_nan)
    non_nan1 = np.array(list(non_nan1))
    x1 = x1[non_nan1]
    y1 = y1[non_nan1]

    x2_non_nan = np.nonzero(~np.isnan(x2))[0]
    y2_non_nan = np.nonzero(~np.isnan(y2))[0]
    non_nan2 = set(x2_non_nan).intersection(y2_non_nan)
    non_nan2 = np.array(list(non_nan2))
    x2 = x2[non_nan2]
    y2 = y2[non_nan2]

    r1 = []
    r2 = []
    for _ in range(iterations):
        idx1 = np.random.choice(np.arange(len(x1)), len(x1), replace=True)
        idx2 = np.random.choice(np.arange(len(x2)), len(x2), replace=True)
        corr1, _ = stats.pearsonr(x1[idx1], y1[idx1])
        corr2, _ = stats.pearsonr(x2[idx2], y2[idx2])
        r1.append(corr1)
        r2.append(corr2)

    t, p = stats.ttest_ind(r1, r2)

    return t, p


def corr_sig(r1, r2, n1, n2):
    print(f"Sample 1: {r1}  {n1}")
    print(f"Sample 1: {r2}  {n2}")
    r1_z = 0.5 * np.log((1 + r1) / (1 - r1))
    r2_z = 0.5 * np.log((1 + r2) / (1 - r2))

    se_diff_r = np.sqrt(1 / (n1 - 3) + 1 / (n2 - 3))
    diff = r1_z - r2_z
    z = abs(diff / se_diff_r)
    p = 1 - stats.norm.cdf(z)

    return z, p


def permutation_test(x, y, samples=10000):
    real_diff = np.nanmean(x) - np.nanmean(y)

    combined_data = np.concatenate((x, y))

    permuted_diffs = []
    for _ in range(samples):
        np.random.shuffle(combined_data)
        perm_group_a = combined_data[: len(x)]
        perm_group_b = combined_data[len(y) :]
        permuted_diffs.append(np.nanmean(perm_group_a) - np.nanmean(perm_group_b))

        p_value = np.sum(np.abs(permuted_diffs) >= np.abs(real_diff)) / samples

    return p_value
