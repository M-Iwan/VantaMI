import itertools
from typing import Literal

import numpy as np
import numpy.typing as npt

import polars as pl

from scipy.stats import mannwhitneyu, wilcoxon, rankdata
from statsmodels.stats.multitest import multipletests

from vantami.stats.utils import round_to_significant


def mwu_rank_biserial(u_stat: float, n1: int, n2: int):
    """
    Rank biserial effect size for Mann-Whitney U-test. Positive value correspond to values
    from population 1 being larger than from population 2. Descriptions are assigned as follows:
        abs(r) < 0.1 -> Negligible
        abs(r) < 0.3 -> Small
        abs(r) < 0.5 -> Medium
        abs(r) >= 0.5 -> Large

    Parameters
    ----------
    u_stat: float
        Test statistic from scipy.stats.mannwhitneyu
    n1: int
        Size of population 1.
    n2: int
        Size of population 2.

    Returns
    -------
    r: float
        Rank biserial effect size
    description: str
        Description of effect size
    """

    r =  (2 * u_stat) / (n1 * n2) - 1

    if (r_abs := np.abs(r)) < 0.1:
        description = "Negligible"
    elif r_abs <= 0.3:
        description = "Small"
    elif r_abs <= 0.5:
        description = "Medium"
    else:
        description = "Large"

    return r, description


def mp_rank_biserial(values_1: npt.NDArray, values_2: npt.NDArray):
    """
    Rank biserial effect size for paired Wilcoxon signed-rank tests.
    Descriptions are assigned as follows:
        abs(r) < 0.1 -> Negligible
        abs(r) < 0.3 -> Small
        abs(r) < 0.5 -> Medium
        abs(r) >= 0.5 -> Large

    Parameters
    ----------
    values_1: npt.NDArray
        Paired values from population 1.
    values_2: npt.NDArray
        Paired values from population 2.

    Returns
    -------
    r: float
        Rank biserial effect size
    description: str
        Description of effect size
    """
    differences = values_1 - values_2
    differences = differences[differences != 0]

    ranks = rankdata(np.abs(differences))

    r_plus = np.sum(ranks[differences > 0])
    r_minus = np.sum(ranks[differences < 0])

    r = (r_plus - r_minus) / (r_plus + r_minus)

    if (r_abs := np.abs(r)) < 0.1:
        description = "Negligible"
    elif r_abs < 0.3:
        description = "Small"
    elif r_abs < 0.5:
        description = "Medium"
    else:
        description = "Large"

    return r, description


def mann_whitney_u_test(values_1: npt.NDArray, values_2: npt.NDArray, label_1: str, label_2: str,
                        min_n: int = 3, alpha: float = 0.05, alternative: str = "two-sided"):
    """
    Run a Mann-Whitney U test between two groups.

    Parameters
    ----------
    values_1: npt.NDArray
        Samples from population 1.
    values_2: npt.NDArray
        Samples from population 2.
    label_1: str
        Name for population 1.
    label_2: str
        Name for population 2.
    min_n: int, default=3
        Minimum sample size required per group.
    alpha: float, default=0.05
        Significance level.
    alternative: str, default="two-sided"
        Alternative hypothesis passed to scipy.stats.mannwhitneyu.
    """

    n1, n2 = len(values_1), len(values_2)
    null_hypothesis = f"{label_1} ~ {label_2}"
    low_n = (n1 < min_n) or (n2 < min_n)

    result = {
        "null_hypothesis": null_hypothesis,
        "label_1": label_1,
        "label_2": label_2,
        "n1": n1,
        "n2": n2,
        "mean_1": None,
        "mean_2": None,
        "median_1": None,
        "median_2": None,
        "u_stat": None,
        "p_value": None,
        "rbc": None,
        "effect_size": None,
        "low_n_flag": low_n,
        "outcome": None,
    }

    if low_n:
        print(f"Sample size too small for <{null_hypothesis}>. N1: {n1}, N2: {n2}")
        return result

    u_stat, p_value = mannwhitneyu(values_1, values_2, alternative=alternative)
    rbc, description = mwu_rank_biserial(u_stat, n1, n2)

    if p_value < alpha:
        if rbc > 0:
            relation = ">"
        elif rbc < 0:
            relation = "<"
        else:
            relation = "~"
    else:
        relation = "~"

    result.update(
        {
            "mean_1": round_to_significant(values_1.mean(), 5),
            "mean_2": round_to_significant(values_2.mean(), 5),
            "median_1": round_to_significant(np.median(values_1), 5),
            "median_2": round_to_significant(np.median(values_2), 5),
            "u_stat": u_stat,
            "p_value": p_value,
            "rbc": rbc,
            "effect_size": description,
            "outcome": f"{label_1} {relation} {label_2}",
        }
    )

    return result


def paired_wilcoxon_test(values_1: npt.NDArray, values_2: npt.NDArray, label_1: str, label_2: str,
                         min_n: int = 3, alpha: float = 0.05, alternative: str = "two-sided"):
    """
    Run a paired Wilcoxon signed-rank test between two groups.

    Parameters
    ----------
    values_1: npt.NDArray
        Paired values from population 1.
    values_2: npt.NDArray
        Paired values from population 2.
    label_1: str
        Name for population 1.
    label_2: str
        Name for population 2.
    min_n: int, default=3
        Minimum number of paired samples required.
    alpha: float, default=0.05
        Significance level.
    alternative: str, default="two-sided"
        Alternative hypothesis passed to scipy.stats.wilcoxon.

    Returns
    -------
    result: dict
        Wilcoxon signed-rank test results and descriptive statistics.
    """

    n1, n2 = len(values_1), len(values_2)
    null_hypothesis = f"{label_1} ~ {label_2}"
    low_n = (n1 < min_n) or (n2 < min_n)

    result = {
        "null_hypothesis": null_hypothesis,
        "label_1": label_1,
        "label_2": label_2,
        "n1": n1,
        "n2": n2,
        "mean_1": None,
        "mean_2": None,
        "median_1": None,
        "median_2": None,
        "w_stat": None,
        "p_value": None,
        "rbc": None,
        "effect_size": None,
        "low_n_flag": low_n,
        "outcome": None,
    }

    if low_n:
        print(f"Sample size too small for <{null_hypothesis}>. N1: {n1}, N2: {n2}")
        return result

    w_stat, p_value = wilcoxon(values_1, values_2, alternative=alternative)
    rbc, effect_size = mp_rank_biserial(values_1, values_2)

    if p_value < alpha:
        if rbc > 0:
            relation = ">"
        elif rbc < 0:
            relation = "<"
        else:
            relation = "~"
    else:
        relation = "~"

    result.update(
        {
            "mean_1": round_to_significant(values_1.mean(), 5),
            "mean_2": round_to_significant(values_2.mean(), 5),
            "median_1": round_to_significant(np.median(values_1), 5),
            "median_2": round_to_significant(np.median(values_2), 5),
            "w_stat": w_stat,
            "p_value": p_value,
            "rbc": rbc,
            "effect_size": effect_size,
            "outcome": f"{label_1} {relation} {label_2}",
        }
    )

    return result


from typing import Literal

import numpy as np
import numpy.typing as npt

from vantami.stats.utils import round_to_significant


def group_paired_bootstrap_test(values_1: npt.NDArray, values_2: npt.NDArray, y_true: npt.NDArray, groups: npt.NDArray,
                                label_1: str, label_2: str, metric: Literal["MAE", "RMSE", "R2"], min_n: int = 3,
                                alpha: float = 0.05, n_bootstrap: int = 5000, seed: int | None = 42,
                                return_distribution: bool = False):
    """
    Compare two paired prediction sets using a group-level percentile bootstrap.

    Parameters
    ----------
    values_1: npt.NDArray
        Predictions from condition 1.
    values_2: npt.NDArray
        Matched predictions from condition 2.
    y_true: npt.NDArray
        Matched observed target values.
    groups: npt.NDArray
        Group assignment for each paired observation. All rows within a group are resampled together.
    label_1: str
        Name of prediction condition 1.
    label_2: str
        Name of prediction condition 2.
    metric: Literal["MAE", "RMSE", "R2"]
        Performance metric to calculate.
        "MAE":
            Mean absolute error.
        "RMSE":
            Root mean squared error.
        "R2":
            Coefficient of determination.
    min_n: int, default=3
        Minimum number of unique groups required.
    alpha: float, default=0.05
        Error rate for the percentile confidence interval. For example,
        alpha=0.05 yields a 95% confidence interval.
    n_bootstrap: int, default=5000
        Number of group-bootstrap replicates.
    seed: int | None, default=42
        Random seed for reproducible resampling. Set to None for
        non-deterministic resampling.
    return_distribution: bool, default=False
        Whether to return the full bootstrap distribution of metric differences.

    Returns
    -------
    result: dict
        Observed metrics for both conditions, paired metric difference, and group-bootstrap percentile confidence interval.
    """

    values_1 = np.asarray(values_1, dtype=float).reshape(-1)
    values_2 = np.asarray(values_2, dtype=float).reshape(-1)
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    groups = np.asarray(groups).reshape(-1)

    if not values_1.shape == values_2.shape == y_true.shape == groups.shape:
        raise ValueError(
            "< values_1 >, < values_2 >, < y_true >, and < groups > must all have equal lengths."
        )

    if metric not in {"MAE", "RMSE", "R2"}:
        raise ValueError("< metric > must be 'MAE', 'RMSE', or 'R2'.")

    if min_n < 1:
        raise ValueError("< min_n > must be at least 1.")

    if not 0 < alpha < 1:
        raise ValueError("< alpha > must be between 0 and 1.")

    if n_bootstrap < 1:
        raise ValueError("< n_bootstrap > must be at least 1.")

    valid_mask = (
            np.isfinite(values_1)
            & np.isfinite(values_2)
            & np.isfinite(y_true)
            & np.fromiter(
        (group is not None for group in groups),
        dtype=bool,
        count=len(groups),
    )
    )

    values_1 = values_1[valid_mask]
    values_2 = values_2[valid_mask]
    y_true = y_true[valid_mask]
    groups = groups[valid_mask]

    if len(y_true) == 0:
        raise ValueError(
            "No valid paired observations remain after removing missing values."
        )

    unique_groups, group_inverse = np.unique(groups, return_inverse=True)

    n_pairs = len(y_true)
    n_groups = len(unique_groups)
    null_hypothesis = f"{label_1} ~ {label_2}"
    low_n = n_groups < min_n

    result = {
        "null_hypothesis": null_hypothesis,
        "label_1": label_1,
        "label_2": label_2,
        "metric": metric,
        "n1": n_pairs,
        "n2": n_pairs,
        "n_pairs": n_pairs,
        "n_groups": n_groups,
        "metric_1": None,
        "metric_2": None,
        "delta": None,
        "alpha": alpha,
        "confidence_level": 1 - alpha,
        "n_bootstrap": n_bootstrap,
        "ci_lower": None,
        "ci_upper": None,
        "low_n_flag": low_n,
        "outcome": None,
    }

    if low_n:
        print(
            f"Too few unique groups for <{null_hypothesis}>. "
            f"Groups: {n_groups}, minimum required: {min_n}."
        )
        return result

    def calculate_metric(y: npt.NDArray, prediction: npt.NDArray) -> float:
        residuals = y - prediction

        if metric == "MAE":
            return float(np.mean(np.abs(residuals)))

        if metric == "RMSE":
            return float(np.sqrt(np.mean(np.square(residuals))))

        total_sum_squares = np.sum(np.square(y - np.mean(y)))

        if total_sum_squares == 0:
            raise ValueError("R2 cannot be calculated because y_true has zero variance.")

        residual_sum_squares = np.sum(np.square(residuals))

        return float(1 - residual_sum_squares / total_sum_squares)

    metric_1 = calculate_metric(y=y_true, prediction=values_1)
    metric_2 = calculate_metric(y=y_true, prediction=values_2)

    if metric in {"MAE", "RMSE"}:
        observed_delta = metric_1 - metric_2
    else:
        observed_delta = metric_2 - metric_1

    group_indices = [np.flatnonzero(group_inverse == group_index) for group_index in range(n_groups)]

    rng = np.random.default_rng(seed)
    bootstrap_deltas = np.empty(n_bootstrap, dtype=float)

    for bootstrap_idx in range(n_bootstrap):
        sampled_group_indices = rng.integers(low=0, high=n_groups, size=n_groups)

        sampled_row_indices = np.concatenate(
            [group_indices[group_index] for group_index in sampled_group_indices]
        )

        bootstrap_metric_1 = calculate_metric(
            y=y_true[sampled_row_indices],
            prediction=values_1[sampled_row_indices],
        )
        bootstrap_metric_2 = calculate_metric(
            y=y_true[sampled_row_indices],
            prediction=values_2[sampled_row_indices],
        )

        if metric in {"MAE", "RMSE"}:
            bootstrap_deltas[bootstrap_idx] = bootstrap_metric_1 - bootstrap_metric_2
        else:
            bootstrap_deltas[bootstrap_idx] = bootstrap_metric_2 - bootstrap_metric_1

    ci_lower = np.quantile(bootstrap_deltas, alpha / 2)
    ci_upper = np.quantile(bootstrap_deltas, 1 - alpha / 2)

    if ci_lower > 0:
        relation = ">"
    elif ci_upper < 0:
        relation = "<"
    else:
        relation = "~"

    result.update(
        {
            "metric_1": round_to_significant(metric_1, 5),
            "metric_2": round_to_significant(metric_2, 5),
            "delta": round_to_significant(observed_delta, 5),
            "ci_lower": round_to_significant(ci_lower, 5),
            "ci_upper": round_to_significant(ci_upper, 5),
            "outcome": f"{label_2} {relation} {label_1}",
        }
    )

    if return_distribution:
        result["bootstrap_distribution"] = bootstrap_deltas

    return result


def run_family_tests(df: pl.DataFrame, value_col: str, eval_cols: str | list[str], repeat_cols: str | list[str],
                     test: Literal["Mann-Whitney", "Paired Wilcoxon"], min_n: int = 3, alpha: float = 0.05,
                     alternative: str = "two-sided", adjustment_method: str = "fdr_bh"):
    """
    Run pairwise tests and adjust p-values within one comparison family.

    Parameters
    ----------
    df: pl.DataFrame
        DataFrame containing observations from one comparison family.
    value_col: str
        Name of the column containing observed values.
    eval_cols: str | list[str]
        Column name(s) whose values are compared pairwise.
    repeat_cols: str | list[str]
        Column name(s) identifying repeated observations.
    test: Literal["Mann-Whitney", "Paired Wilcoxon"]
        Statistical test to apply.
    min_n: int, default=3
        Minimum sample size required for a test.
    alpha: float, default=0.05
        Significance level.
    alternative: Literal["two-sided", "less", "greater"]
        Alternative hypothesis passed to the selected SciPy test.
    adjustment_method: str, default="fdr_bh"
        P-value adjustment method passed to `statsmodels.stats.multitest.multipletests`.

    Returns
    -------
    pl.DataFrame
        Test results with effect sizes, adjusted p-values, and rejection flags.

    Notes
    -----
    Last updated: vantami 0.6.1rc6
    """

    if isinstance(eval_cols, str):
        eval_cols = [eval_cols]

    if isinstance(repeat_cols, str):
        repeat_cols = [repeat_cols]

    required_cols = [value_col, *eval_cols, *repeat_cols]
    missing_cols = set(required_cols) - set(df.columns)

    if missing_cols:
        raise ValueError(f"DataFrame is missing required columns: {sorted(missing_cols)}.")

    if test not in {"Mann-Whitney", "Paired Wilcoxon"}:
        raise ValueError("< test > must be 'Mann-Whitney' or 'Paired Wilcoxon'.")

    if alternative not in {"two-sided", "less", "greater"}:
        raise ValueError("< alternative > must be 'two-sided', 'less', or 'greater'.")

    if min_n < 1:
        raise ValueError("< min_n > must be at least 1.")

    if not 0 < alpha < 1:
        raise ValueError("< alpha > must be between 0 and 1.")

    try:
        multipletests([1.0], alpha=alpha, method=adjustment_method)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid adjustment_method: {adjustment_method!r}.") from exc

    df = df.cast({
        value_col: pl.Float64,
        **{col: pl.String for col in eval_cols + repeat_cols},
    })

    test_fn = {
        "Mann-Whitney": mann_whitney_u_test,
        "Paired Wilcoxon": paired_wilcoxon_test,
    }[test]

    family_results = []

    for eval_col in eval_cols:
        eval_results = []
        eval_pairs = itertools.combinations(df[eval_col].drop_nulls().unique().to_list(), r=2)

        remaining_eval_cols = [col for col in eval_cols if col != eval_col]
        key_cols = remaining_eval_cols + repeat_cols

        for pair in eval_pairs:
            pair_df = df.filter(pl.col(eval_col).is_in(pair))

            pair_df = pair_df.with_columns(
                pl.struct(key_cols).map_elements(
                    lambda struct: ":".join(struct[key] for key in key_cols),
                    return_dtype=pl.String,
                ).alias("_pair_key")
            ).pivot(
                index="_pair_key",
                on=eval_col,
                values=value_col,
            )

            values_1 = pair_df[pair[0]].to_numpy().reshape(-1)
            values_2 = pair_df[pair[1]].to_numpy().reshape(-1)

            if test == "Paired Wilcoxon" and values_1.shape != values_2.shape:
                raise ValueError("Paired Wilcoxon test requires values_1 and values_2 to have equal lengths.")

            result = test_fn(
                values_1=values_1,
                values_2=values_2,
                label_1=pair[0],
                label_2=pair[1],
                min_n=min_n,
                alpha=alpha,
                alternative=alternative,
            )

            eval_results.append(pl.DataFrame(result))

        if eval_results:
            family_results.append(
                pl.concat(eval_results).with_columns(
                    pl.lit(eval_col).alias("Evaluation")
                )
            )

    if not family_results:
        raise ValueError("No pairwise comparisons could be generated for the supplied family.")

    results = pl.concat(family_results).with_row_index("_row_id")
    valid_results = results.filter(pl.col("p_value").is_not_null())

    if valid_results.height:
        reject_null, p_value_adjusted, _, _ = multipletests(
            valid_results["p_value"].to_numpy(),
            alpha=alpha,
            method=adjustment_method,
        )

        adjusted_results = valid_results.with_columns(
            pl.Series("p_value_adjusted", p_value_adjusted),
            pl.Series("reject_null", reject_null),
        ).select(
            "_row_id",
            "p_value_adjusted",
            "reject_null",
        )

        results = results.join(
            adjusted_results,
            on="_row_id",
            how="left",
        )
    else:
        results = results.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("p_value_adjusted"),
            pl.lit(False).alias("reject_null"),
        )

    return results.with_columns(
        pl.col("reject_null").fill_null(False),
        pl.when(pl.col("reject_null").fill_null(False))
        .then(pl.col("outcome"))
        .otherwise(pl.col("null_hypothesis"))
        .alias("outcome_adjusted"),
    ).drop("_row_id")


def run_multiple_family_tests(df: pl.DataFrame, value_col: str, eval_cols: str | list[str], family_cols: str | list[str],
                              repeat_cols: str | list[str], test: Literal["Mann-Whitney", "Paired Wilcoxon"], min_n: int = 3,
                              alpha: float = 0.05, alternative: str = "two-sided", adjustment_method: str = "fdr_bh"):
    """
    Run pairwise tests across multiple comparison families.

    Parameters
    ----------
    df: pl.DataFrame
        DataFrame containing observed values and comparison columns.
    value_col: str
        Name of the column containing observed values.
    eval_cols: str | list[str]
        Column name(s) whose values are compared pairwise.
    family_cols: str | list[str]
        Column name(s) defining multiple-testing families.
    repeat_cols: str | list[str]
        Column name(s) identifying repeated observations.
    test: Literal["Mann-Whitney", "Paired Wilcoxon"]
        Statistical test to apply.
    min_n: int, default=3
        Minimum sample size required for a test.
    alpha: float, default=0.05
        Significance level.
    alternative: Literal["two-sided", "less", "greater"]
        Alternative hypothesis passed to the selected SciPy test.
    adjustment_method: str, default="fdr_bh"
        P-value adjustment method passed to `statsmodels.stats.multitest.multipletests`

    Returns
    -------
    pl.DataFrame
        Family-wise test results with adjusted p-values and effect sizes.

    Notes
    -----
    Last updated: vantami 0.6.1rc6
    """

    if isinstance(family_cols, str):
        family_cols = [family_cols]

    if isinstance(eval_cols, str):
        eval_cols = [eval_cols]

    if isinstance(repeat_cols, str):
        repeat_cols = [repeat_cols]

    required_cols = [value_col, *eval_cols, *family_cols, *repeat_cols]
    missing_cols = set(required_cols) - set(df.columns)

    if missing_cols:
        raise ValueError(f"DataFrame is missing required columns: {sorted(missing_cols)}.")

    if test not in {"Mann-Whitney", "Paired Wilcoxon"}:
        raise ValueError("< test > must be 'Mann-Whitney' or 'Paired Wilcoxon'.")

    if alternative not in {"two-sided", "less", "greater"}:
        raise ValueError("< alternative > must be 'two-sided', 'less', or 'greater'.")

    if min_n < 1:
        raise ValueError("< min_n > must be at least 1.")

    if not 0 < alpha < 1:
        raise ValueError("< alpha > must be between 0 and 1.")

    try:
        multipletests([1.0], alpha=alpha, method=adjustment_method)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid adjustment_method: {adjustment_method!r}.") from exc

    df = df.cast({
        value_col: pl.Float64,
        **{col: pl.String for col in family_cols + eval_cols + repeat_cols},
    })

    family_values = [
        sorted(df[col].drop_nulls().unique().to_list()) for col in family_cols
    ]

    results = []

    for family in itertools.product(*family_values):
        family_filter = pl.lit(True)

        for family_col, value in zip(family_cols, family):
            family_filter &= pl.col(family_col) == value

        family_df = df.filter(family_filter)

        family_results = run_family_tests(
            df=family_df,
            value_col=value_col,
            eval_cols=eval_cols,
            repeat_cols=repeat_cols,
            test=test,
            min_n=min_n,
            alpha=alpha,
            alternative=alternative,
            adjustment_method=adjustment_method,
        ).with_columns(
            pl.lit(":".join(family)).alias("Family")
        )

        results.append(family_results)

    return pl.concat(results)
