import pathlib
import matplotlib
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from pandas.api.types import is_object_dtype, is_string_dtype
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

OUTPUT_DIR = pathlib.Path("output/").expanduser()
DATA_DIR = pathlib.Path("data/").resolve()


def parse_file(file_name: str) -> pd.DataFrame:
    """
    Convert input file into pathlib.Path() object, and parse TSV and CSV tables using pandas.

    Args:
        file_name: String representation of file path.

    Returns:
        Pandas dataframe object.
    """
    # convert to path object
    file_path = (DATA_DIR / file_name).resolve()

    if not file_path.is_relative_to(DATA_DIR):
        raise PermissionError("Access denied: file is outside the permitted directory.")

    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    if file_path.suffix.lower() == ".tsv":
        return pd.read_csv(file_path, sep="\t")

    elif file_path.suffix.lower() == ".csv":
        return pd.read_csv(file_path)

    raise ValueError("Only CSV and TSV files are supported.")


def missing_values(file_name: str) -> dict:
    """
    Parse input file and quantify missingness per column.
    Calculates the count and percentage of null values for each column in the dataframe.

    Args:
        file_name: String representation of file path.

    Returns:
        JSON-style dictionary with missing value statistics for each column.
        Example: {"column_name": {"null_count": 5, "missing_percentage": 0.2}}
    """
    # parse file into dataframe
    data = parse_file(file_name=file_name)

    my_response = {}

    # Iterate over columns to check for nulls
    for col in data.columns:
        null_count = data[col].isnull().sum()
        total_count = len(data)

        if total_count > 0:
            missing_pct = (null_count / total_count) * 100
        else:
            missing_pct = 0.0

        my_response[col] = {
            "null_count": int(null_count),
            "missing_percentage": float(missing_pct)
        }

    return my_response


def duplicate_rows(file_name: str) -> dict:
    """
    Parse input file and identify duplicate observations.
    Identifies rows that are exact duplicates of another row in the dataframe.

    Args:
        file_name: String representation of file path.

    Returns:
        JSON-style dictionary with duplicate information including indices of duplicates.
        Example: {"total_duplicates": 5, "duplicate_row_indices": [0, 1, 2]}
    """
    # parse file into dataframe
    data = parse_file(file_name=file_name)

    total_rows = len(data)

    # Identify duplicated rows (including the first occurrence if subset=True in general logic,
    # but here we look for all instances that are duplicates).
    # is_duplucated() returns True for all duplicates except the first.
    # We want to capture the indices of rows marked as duplicates.
    duplicate_mask = data.duplicated(keep='all')
    duplicate_indices = data.index[duplicate_mask].tolist()

    count_duplicates = len(duplicate_indices)

    my_response = {
        "total_rows": int(total_rows),
        "unique_rows": int(data[~data.duplicated()].shape[0]),
        "duplicates_found": int(count_duplicates),
        "duplicate_row_indices": duplicate_indices
    }

    return my_response


def outlier_detection(file_name: str, method: str = "iqr") -> dict:
    """
    Parse input file and identify potential outliers in numerical variables.
    Uses the IQR method (default) or Z-Score to flag potential outliers.

    Args:
        file_name: String representation of file path.
        method: String, detection method ("iqr" or "zscore"). Defaults to "iqr".

    Returns:
        JSON-style dictionary with outlier statistics for each numerical column.
        Example: {"column_name": {"lower_bound": -1.5, "upper_bound": 2.5, "outlier_count": 3}}
    """
    # parse file into dataframe
    data = parse_file(file_name=file_name)

    my_response = {}

    # Select allowed methods
    if method not in {"iqr", "zscore"}:
        raise ValueError(f"Invalid method '{method}'. Choose 'iqr' or 'zscore'.")

    # Identify numerical columns similar to describe_table logic
    for col in data.columns:
        if pd.api.types.is_numeric_dtype(data[col]):
            col_data = pd.to_numeric(data[col], errors="coerce")

            # Remove NaNs for calculation of bounds
            valid_data = col_data.dropna()

            if len(valid_data) < 3:
                continue

            lower_bound = None
            upper_bound = None
            outlier_count = 0

            if method == "iqr":
                Q1 = valid_data.quantile(0.25)
                Q3 = valid_data.quantile(0.75)
                IQR = Q3 - Q1

                lower_bound = float(Q1 - 1.5 * IQR)
                upper_bound = float(Q3 + 1.5 * IQR)

                # Count outliers based on original data (including NaNs treated as non-outliers usually,
                # but we count valid values falling outside bounds)
                outlier_mask = (col_data < lower_bound) | (col_data > upper_bound)
                outlier_count = int(outlier_mask.sum())

            elif method == "zscore":
                mean = valid_data.mean()
                std = valid_data.std()

                if std > 0:
                    z_scores = (col_data - mean) / std
                    # Flag values with absolute z-score > 3
                    outlier_mask = abs(z_scores) > 3.0
                    outlier_count = int(outlier_mask.sum())

                    # Calculate bounds for reporting
                    lower_bound = float(mean - 3.0 * std)
                    upper_bound = float(mean + 3.0 * std)

                else:
                    lower_bound = None
                    upper_bound = None

            if not pd.isna(lower_bound):
                my_response[col] = {
                    "lower_bound": lower_bound,
                    "upper_bound": upper_bound,
                    "outlier_count": outlier_count,
                    "method": method
                }

    return my_response


def data_type_inspection(file_name: str) -> dict:
    """
    Parse input file and identify incorrectly classified variables.
    Compares inferred pandas dtype against content heuristics (e.g., numeric strings stored as object).

    Args:
        file_name: String representation of file path.

    Returns:
        JSON-style dictionary containing potential type mismatches found.
        Example: {"column_name": {"detected": "object", "inferred": "int64", "reason": "All numeric values"}}
    """
    # parse file into dataframe
    data = parse_file(file_name=file_name)

    my_response = {
        "mismatches": []
    }

    for col in data.columns:
        current_dtype = str(data[col].dtype)
        detected_dtype = data[col].dtype

        is_potential_mismatch = False
        inferred_dtype = None
        reason = ""

        # Check if column is object/string but looks numeric
        if is_object_dtype(data[col]) or is_string_dtype(data[col]):
            # Try to convert to numeric
            converted = pd.to_numeric(data[col], errors="coerce")
            non_null_count = converted.notna().sum()

            if non_null_count > 0 and non_null_count == len(converted):
                is_potential_mismatch = True
                inferred_dtype = "numeric"
                reason = "Column contains only numeric values but dtype is object."

        # Check for mixed types that pandas may have collapsed strangely (e.g. strings with numbers)
        if str(detected_dtype) == 'object':
            unique_sample = data[col].dropna().sample(min(10, len(data[col])))
            if not unique_sample.empty:
                # If first few non-null are all numeric-like but stored as strings
                pass  # Already handled by pd.to_numeric check above generally.

        if is_potential_mismatch:
            my_response["mismatches"].append({
                "column": col,
                "detected_dtype": str(detected_dtype),
                "suggested_dtype": inferred_dtype,
                "reason": reason
            })

    return my_response


def describe_table(file_name: str) -> dict:
    """
    Parse input file and describe its columns.
    Can be used for general statistics on the input table and learn the data types of each column.

    Args:
        file_name: String representation of file path.

    Returns:
        JSON-style dictionary with the findings in the table.
    """
    # parse file into dataframe
    data = parse_file(file_name=file_name)

    # output message
    my_response = {
        "rows": data.shape[0],
        "columns": data.shape[1],
        "categorical_columns": {},
        "quantitative_columns": {},
    }
    # quantitative values
    for my_col in data.columns:
        if pd.api.types.is_numeric_dtype(data[my_col]):
            my_response["quantitative_columns"][my_col] = {}
            my_response["quantitative_columns"][my_col]["number_of_unique_values"] = data[my_col].nunique()
            my_response["quantitative_columns"][my_col]["mean"] = data[my_col].mean()
            my_response["quantitative_columns"][my_col]["std"] = data[my_col].std()
            my_response["quantitative_columns"][my_col]["max_value"] = data[my_col].max()
            my_response["quantitative_columns"][my_col]["min_value"] = data[my_col].min()
        elif is_object_dtype(data[my_col]) or is_string_dtype(data[my_col]) or isinstance(data[my_col].dtype, pd.CategoricalDtype):
            my_response["categorical_columns"][my_col] = {}
            my_response["categorical_columns"][my_col]["number_of_unique_values"] = data[my_col].nunique()
            my_response["categorical_columns"][my_col]["unique_values"] = sorted(set(data[my_col].unique()))


    return my_response


def correlation_test(file_name: str, col_a: str, col_b: str, test: str = "pearson") -> dict:
    """
    Parse input file and perform correlation testing between the two specified columns.
    The test can be specified between pearson and spearman correlation

    Args:
        file_name: String, file path.
        col_a: String, first column of interest in tabular file.
        col_b: String, second column of interest in tabular file.
        test: String, may take values "pearson" or "spearman" for corresponding test.

    Returns:
        JSON-style dictionary with the association results
    """
    # implemented tests
    allowed_tests = {"pearson", "spearman"}

    # parse file into dataframe
    data = parse_file(file_name=file_name)

    # validate inputs
    if col_a is None or len(col_a) == 0:
        raise ValueError("Column 'col_a' cannot be empty or missing.")
    if col_b is None or len(col_b) == 0:
        raise ValueError("Column 'col_b' cannot be empty or missing.")
    if not (test in allowed_tests):
        raise ValueError(
            f"Invalid 'correlation_test' value: '{test}'. Choose one of: {','.join(allowed_tests)}"
        )

    # validate columns
    if (not (col_a in data.columns)) or (not (col_b in data.columns)):
        raise ValueError("One or both columns do not exist.")

    # convert to numeric, removing errors
    x = pd.to_numeric(data[col_a], errors="coerce")
    y = pd.to_numeric(data[col_b], errors="coerce")
    # remove observations with missing values in either column
    valid = x.notna() & y.notna()
    x = x[valid]
    y = y[valid]

    # sample size validation
    if len(x) < 3:
        raise ValueError("Insufficient observations for correlation.")
    # variability validation
    if x.nunique() < 2 or y.nunique() < 2:
        raise ValueError("Correlation requires non-constant variables.")

    # Perform statistical test
    if test == "pearson":
        result = stats.pearsonr(x, y)
    else:
        result = stats.spearmanr(x, y)

    # Extract results
    coefficient = result.statistic
    p_value = result.pvalue

    # format everything in a python dictionary
    my_response = {
        "test": test,
        "column_a": col_a,
        "column_b": col_b,
        "coefficient": float(coefficient),
        "p_value": float(p_value),
        "sample_size": len(x),
        "excluded_observations": len(data) - len(x),
    }

    return my_response


def plot_principal_components(file_name: str, quant_cols: list[str], output_file: str, color_defining_col: str = "") -> tuple[str, str]:
    """
    Parses the input file and uses the columns quantitative values to perform Principal Component Analysis (PCA).
    The first principal component (PC-1) and the second principal component (PC-2) will then be used to generate
    a figure projection of the data points. Optionally, the hue_col will determine if the data points should be
    colored based on a column's value.

    Args:
         file_name: string pointing to input file
         quant_cols: list of column names with quantitative values that can be used for PCA
         output_file: string of just output file name
         color_defining_col: set to column name (from the dataframe) with categorical variables that should define the markers' color, leave empty if no column should be used

    Returns:
        A tuple of two strings: The output path for the PCA projection figure and The dataframe formatted as a JSON-style string.
    """
    # check that output directory exists
    output_path = pathlib.Path(OUTPUT_DIR / output_file).expanduser()
    if not output_path.parent.is_dir():
        raise ValueError(f"Output directory: {output_path.parent} does not exist!")

    # parse data
    data = parse_file(file_name=file_name)

    # check that at least two columns are present for the PCA
    if len(quant_cols) < 2:
        raise ValueError("PCA requires at least two quantitative columns.")

    # identify missing columns
    missing_cols = set(quant_cols) - set(data.columns)
    if missing_cols:
        raise ValueError(f"Quantitative columns not found: {missing_cols}")

    if (color_defining_col != "") and (not (color_defining_col in data.columns)):
        raise ValueError(f"Hue column '{color_defining_col}' not found.")

    # extract quantitative data
    x = data[quant_cols].copy()
    # ensure numerical values
    x = x.apply(pd.to_numeric, errors="coerce")

    # standardize values
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    # perform PCA
    pca = PCA(n_components=2)
    components = pca.fit_transform(x_scaled)

    # construct plotting dataframe
    plot_data = pd.DataFrame(components, columns=["PC-1", "PC-2"], index=x.index)

    # plotting
    plt.figure(figsize=(12, 8))

    if color_defining_col:
        # get unique categories
        plot_data[color_defining_col] = data[color_defining_col]
        categories = plot_data[color_defining_col].unique()
        # generate a color for each category
        cmap = matplotlib.colormaps["tab20"]
        color_map = {category: cmap(i % 20) for i, category in enumerate(categories)}
        # assign colors to observations
        plot_data["color"] = plot_data[color_defining_col].map(color_map)
        #
        plt.scatter(plot_data["PC-1"], plot_data["PC-2"], c=plot_data["color"], alpha=0.7)

        plt.legend(
            handles=[
                Line2D([0], [0], marker="o", color="w", markerfacecolor=color, label=str(category), markersize=8) for category, color in color_map.items()
            ],
            title=color_defining_col
        )

    else:
        plt.scatter(plot_data["PC-1"], plot_data["PC-2"], c="blue", alpha=0.7)

    # annotate explained variance
    explained_variance = pca.explained_variance_ratio_

    plt.title("Principal Component Analysis", fontsize=18, weight="bold")
    plt.xlabel(f"PC-1 ({explained_variance[0]:.1%} variance)", fontsize=12)
    plt.ylabel(f"PC-2 ({explained_variance[1]:.1%} variance)", fontsize=12)

    plt.savefig(output_path, dpi=300)
    plt.close()

    return str(output_path), plot_data.to_json()