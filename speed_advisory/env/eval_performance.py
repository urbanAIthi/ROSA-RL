import os
import numpy as np
import pandas as pd
from typing import List, Union


def evaluate_performance(experiment_name: str,
                         evaluation_scenarios: List[Union[str, int]],
                         metrics: List[str],
                         pre_eval_data: List[List[float]],
                         eval_data: List[List[float]]) -> None:
    """
    Compares performance metrics for baseline and ROSA across multiple scenarios
    and saves results to an Excel file.
    """

    # ----------------------------------
    # Create numeric base DataFrame
    # ----------------------------------
    df = pd.DataFrame(
        index=metrics,
        columns=evaluation_scenarios,
        dtype="float64"
    )

    # Add rows for raw stop values if needed
    if "number_stops" in metrics:
        df.loc["number_stops (pre)"] = np.nan
        df.loc["number_stops (eval)"] = np.nan

    # Fill DataFrame
    for metric, pre_values, eval_values in zip(metrics, pre_eval_data, eval_data):

        if len(pre_values) != len(eval_values):
            raise ValueError(f"Mismatched lengths for {metric}.")

        for scenario, pre_val, eval_val in zip(evaluation_scenarios, pre_values, eval_values):

            # Store raw stop values
            if metric == "number_stops":
                df.at["number_stops (pre)", scenario] = float(pre_val)
                df.at["number_stops (eval)", scenario] = float(eval_val)

            # Compute percentage change
            if pre_val != 0:
                percentage_change = round((eval_val - pre_val) / pre_val * 100, 2)
            elif eval_val > 0:
                percentage_change = 100.0
            else:
                percentage_change = 0.0

            df.at[metric, scenario] = percentage_change

    # Compute Average Savings
    df["Average Savings per Trip"] = (
        df.drop(
            index=["number_stops (pre)", "number_stops (eval)"],
            errors="ignore"
        )
        .mean(axis=1)
        .round(2)
    )

    # Split Optimizable / Non-Optimizable
    if "number_stops (pre)" in df.index:

        optimizable_cols = df.columns[
            df.loc["number_stops (pre)"] == 1
        ]

        non_optimizable_cols = df.columns[
            df.loc["number_stops (pre)"] == 0
        ]

        df_opt = df[optimizable_cols].copy()
        df_nonopt = df[non_optimizable_cols].copy()

        df_opt["aggregated"] = df_opt.mean(axis=1).round(2)
        df_nonopt["aggregated"] = df_nonopt.mean(axis=1).round(2)

    else:
        df_opt = pd.DataFrame()
        df_nonopt = pd.DataFrame()


    # Formatting (display only)
    # "+" only for percentage metrics
    # NOT for number_stops rows
    def format_value(value, row_name):
        if pd.isna(value):
            return value

        value = round(float(value), 2)

        if row_name in ["number_stops (pre)", "number_stops (eval)"]:
            return value

        return f"+{value}" if value > 0 else value

    df_display = df.copy()

    for row in df_display.index:
        df_display.loc[row] = [
            format_value(val, row)
            for val in df_display.loc[row]
        ]

    df_opt_display = df_opt.copy()
    df_nonopt_display = df_nonopt.copy()

    for dataframe in [df_opt_display, df_nonopt_display]:
        if not dataframe.empty:
            for row in dataframe.index:
                dataframe.loc[row] = [
                    format_value(val, row)
                    for val in dataframe.loc[row]
                ]

    # Save to Excel
    output_dir = os.path.join("runs", experiment_name)
    os.makedirs(output_dir, exist_ok=True)

    excel_file_path = os.path.join(
        output_dir,
        f"Performance_Evaluation_{experiment_name}.xlsx"
    )

    with pd.ExcelWriter(excel_file_path, engine="openpyxl") as writer:
        df_display.to_excel(writer, sheet_name="All Scenarios", index_label="Metric")

        if not df_opt_display.empty:
            df_opt_display.to_excel(writer, sheet_name="Optimizable")

        if not df_nonopt_display.empty:
            df_nonopt_display.to_excel(writer, sheet_name="Non optimizable")


if __name__ == "__main__":
    raise NotImplementedError("This script is not intended to be run directly.")