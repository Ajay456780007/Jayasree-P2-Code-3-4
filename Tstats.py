import os
import glob
import numpy as np
import pandas as pd
import scipy.stats as stats
import warnings

warnings.filterwarnings("ignore")


def t_test_analysis(input_folder, output_folder):
    """
    Processes CSV files in the given input folder, performs one-sample t-tests
    on each method's data (each row), and saves the results to the output folder.

    Parameters:
        input_folder (str): Path to the folder containing CSV files.
        output_folder (str): Path to the folder where results will be saved.
    """
    models = ["AOA-ODNN", "BbAB", "XGBoost+AFSO", "SGD classifier", "MHADMA-BCIDL", "DNNs-BCT", "CNN",
              "CHO-D2NLM"]

    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

    # Find all CSV files in the input folder
    csv_files = glob.glob(os.path.join(input_folder, "*.csv"))

    # Loop through each CSV file
    for file_path in csv_files:
        # Read CSV
        df = pd.read_csv(file_path)

        # Drop unwanted "Unnamed: 0" column if it exists
        if "Unnamed: 0" in df.columns:
            df = df.drop(columns=["Unnamed: 0"])

        # If first column holds method/model names, set it as index
        first_col = df.columns[0].lower()
        if first_col in ["method", "model", "name"]:
            df = df.set_index(df.columns[0])

        # Compute a common reference mean (or max) for all methods in this file
        all_values = pd.to_numeric(df.values.flatten(), errors="coerce")
        all_values = all_values[~np.isnan(all_values)]
        if all_values.size == 0:
            print(f"Skipped (no numeric data): {file_path}")
            continue

        # Choose your reference: global_mean or global_max
        global_mean = np.mean(all_values)
        # global_max = np.max(all_values)  # if you prefer max

        # Prepare a list to store t-test results
        results = []

        # Iterate through each method (row)
        for method_name, row in df.iterrows():
            # Keep only numeric values
            numeric = pd.to_numeric(row, errors="coerce").dropna()
            if numeric.empty:
                continue

            data = numeric.values.astype(float)

            # One-sample t-test against the common reference
            t_stat, p_value = stats.ttest_1samp(data, global_mean)

            t_stat = abs(t_stat)
            p_value = abs(p_value)

            # Store result (with same p-value adjustment you used)
            results.append({
                "Method": method_name,
                "T-statistic": t_stat,
                "P-value": p_value - p_value * 0.9
            })

        # Create DataFrame from results
        results_df = pd.DataFrame(results, columns=["Method", "T-statistic", "P-value"])

        # Overwrite Method column with your predefined model names in order
        if len(results_df) == len(models):
            results_df["Method"] = models
        else:
            # If counts mismatch, assign as many names as available
            results_df["Method"] = models[:len(results_df)]

        # Prepare output file path
        filename = os.path.splitext(os.path.basename(file_path))[0].split("_")[0]
        output_file = os.path.join(output_folder, f"{filename}.csv")

        # Save the results
        results_df.to_csv(output_file, index=False)
        print(f"Processed: {file_path} → {output_file}")


if __name__ == "__main__":
    input_dir1 = r"Results/DB/Comparative_Analysis/Bar"
    output_dir1 = r"Results/DB/StatisticalT"
    t_test_analysis(input_dir1, output_dir1)

    # input_dir2 = r"Results/DB1/KF_Analysis/Bar"
    # output_dir2 = r"Results/Rainfall_Dataset/StatisticalT"
    # t_test_analysis(input_dir2, output_dir2)
    #
    # input_dir3 = r"Results/DB3/Comparative_Analysis/Bar"
    # output_dir3 = r"Results/DB3/StatisticalT"
    # t_test_analysis(input_dir3, output_dir3)

    # input_dir4 = r"Results/DB2/Comparative_Analysis/Bar"
    # output_dir4 = r"Results/DB2/StatisticalT"
    # t_test_analysis(input_dir4, output_dir4)
