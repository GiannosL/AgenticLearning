import pathlib
import pandas as pd

from src import DATA_DIR, DATASET_REGISTRY


def parse_file(file_name: str) -> dict:
    """
    Convert input file into pathlib.Path() object, and parse TSV and CSV tables using pandas.

    Args:
        file_name: String representation of file path.

    Returns:
        MyDataFrame object containing the pandas dataframe in a pydantic format.
    """
    # convert to path object
    file_path = pathlib.Path(file_name)

    # check that the file is in the directory that the LLM has permission for
    if not file_path.is_relative_to(DATA_DIR):
        raise PermissionError("Access denied: file is outside the permitted directory.")

    # check that file exists
    if file_path.is_file():
        if file_path.suffix.lower() == ".tsv":
            DATASET_REGISTRY["my_df"] = pd.read_csv(file_path, sep="\t")
        elif file_path.suffix.lower() == ".csv":
            DATASET_REGISTRY["my_df"] = pd.read_csv(file_path, sep=",")
        else:
            raise ValueError("Please provide tab '\\t' or comma ',' .separated file.")

        return DATASET_REGISTRY
    else:
        raise ValueError(f"File: \"{file_name}\" does not exist. Please check file path.")


def describe_dataframe(data_dict: dict) -> str:
    """
    Generate a textual description of a pandas DataFrame.

    Includes:
    - Number of rows and columns.
    - Column names.
    - Categorical columns with their number of unique values.
    - Continuous columns with their range, mean, and standard deviation.
    - Missing values per column.

    Args:
        data_dict: Pydantic dataframe object.

    Returns:
        String describing the dataframe.
    """
    # extract pandas dataframe from Pydantic object
    my_df = data_dict["my_df"]

    # deal with empty dfs before it raises errors
    if my_df.empty:
        return f"Dataset contains {my_df.shape[0]} rows and {my_df.shape[1]} columns."

    # general information
    n_rows, n_cols = my_df.shape
    description = [
        f"Dataset overview:",
        f"- Number of rows: {n_rows:,}",
        f"- Number of columns: {n_cols:,}",
        f"- Column names: {', '.join(map(str, my_df.columns))}",
        ""
    ]

    # dentify numerical and categorical columns
    numerical_cols = [
        col for col in my_df.columns
        if pd.api.types.is_numeric_dtype(my_df[col]) and not pd.api.types.is_bool_dtype(my_df[col])
    ]

    categorical_cols = [
        col for col in my_df.columns
        if col not in numerical_cols
    ]

    # Categorical columns
    description.append("Categorical columns:")
    if categorical_cols:
        for col in categorical_cols:
            n_unique = my_df[col].nunique()
            n_missing = my_df[col].isna().sum()

            description.append(f"- {col}: {n_unique:,} unique values ({n_missing:,} missing)")
    else:
        description.append("- None")

    description.append("")

    # Numerical columns
    description.append("Continuous columns:")
    if numerical_cols:
        for col in numerical_cols:
            series = my_df[col].dropna()

            if series.empty:
                description.append(f"- {col}: No valid numerical values")
                continue

            description.append(
                f"- {col}: "
                f"Range [{series.min():.3f}, {series.max():.3f}], "
                f"Mean = {series.mean():.3f}, "
                f"Std = {series.std():.3f}, "
                f"{my_df[col].isna().sum():,} missing"
            )
    else:
        description.append("- None")

    return "\n".join(description)
