import json
import ollama
import inspect
import pathlib
import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = pathlib.Path("data/").expanduser()
DATASET_REGISTRY = dict()


def main():
    # initialize agent
    eda = ExploratoryDataAnalyst()

    # loop controlling user-agent interaction
    while True:
        # extract user input
        user_input = input("\n[ ] User (exit with \"bye\"): ")
        if user_input.lower() == "bye":
            break
        # task defined by user
        user_task = {"role": "user", "content": user_input}
        # run LLM-based agent
        eda.generate_response(user_task=user_task)
        # show message history
        print(eda.get_response())

    # print entire process when the pipeline is finished
    eda.show_message_history()


def parse_file(file_name: str) -> pd.DataFrame:
    """
    Convert input file into pathlib.Path() object, and parse TSV and CSV tables using pandas.

    Args:
        file_name: String representation of file path.

    Returns:
        Pandas dataframe object.
    """
    # convert to path object
    file_path = pathlib.Path(file_name).expanduser()

    # check that the file is in the directory that the LLM has permission for
    if not file_path.is_relative_to(DATA_DIR):
        raise PermissionError("Access denied: file is outside the permitted directory.")

    # check that file exists
    if file_path.is_file():
        if file_path.suffix.lower() == ".tsv":
            my_df = pd.read_csv(file_path, sep="\t")
        elif file_path.suffix.lower() == ".csv":
            my_df = pd.read_csv(file_path, sep=",")
        else:
            raise ValueError("Please provide tab '\\t' or comma ',' .separated file.")

        return my_df
    else:
        raise ValueError(f"File: \"{file_name}\" does not exist. Please check file path.")


def describe_table(file_name: str) -> str:
    """
    Parse input file and describe its columns.
    Can be used for general statistics on the input table and learn the data types of each column.

    Args:
        file_name: String representation of file path.

    Returns:
        JSON-style string with the findings in the table.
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
            my_response["quantitative_columns"][my_col]["unique_values"] = data[my_col].nunique()
            my_response["quantitative_columns"][my_col]["mean"] = data[my_col].mean()
            my_response["quantitative_columns"][my_col]["std"] = data[my_col].std()
            my_response["quantitative_columns"][my_col]["max_value"] = data[my_col].max()
            my_response["quantitative_columns"][my_col]["min_value"] = data[my_col].min()
        elif pd.api.types.is_categorical_dtype(data[my_col]):
            my_response["categorical_columns"][my_col] = {}
            my_response["categorical_columns"][my_col]["unique values"] = data[my_col].nunique()

    return json.dumps(my_response, default=str)


def correlation_test(file_name: str, col_a: str, col_b: str, test: str = "pearson") -> str:
    """
    Parse input file and perform correlation testing between the two specified columns.
    The test can be specified between pearson and spearman correlation

    Args:
        file_name: String, file path.
        col_a: String, first column of interest in tabular file.
        col_b: String, second column of interest in tabular file.
        test: String, may take values "pearson" or "spearman" for corresponding test.

    Returns:
        JSON-stype string with the association results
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

    #
    x = np.asarray(data[col_a]).flatten()
    y = np.asarray(data[col_b]).flatten()

    # Perform statistical test
    if test == "pearson":
        result = stats.pearsonr(x, y)
    else:
        result = stats.spearmanr(x, y)

    # Extract results
    coefficient = result.statistic
    p_value = result.pvalue

    response = {
        "test": test,
        "column_a": col_a,
        "column_b": col_b,
        "coefficient": coefficient,
        "p_value": p_value,
        "sample_size": len(x),
    }

    return json.dumps(response, default=str)


class ExploratoryDataAnalyst:
    def __init__(self, max_iterations: int = 50):
        # LLM model
        self._model = "qwen3.5:2b"
        # maximum number of tool calling iterations
        self._max_iter = max_iterations

        # LLM "personality"
        self._llm_task = {
            "role": "system",
            "content": (
                "You are an LLM part of an Agent. Your expertise is scientific research. "
                "When you are asked questions about a dataset you should perform exploratory data analysis."
            )
        }

        # tools at LLM's disposal
        self._llm_tools = [describe_table, correlation_test]
        self._tool_dispatch = {t.__name__: t for t in self._llm_tools}

        # initialize message history with LLM's role only
        self._message_history: list[dict] = [self._llm_task]

    def generate_response(self, user_task: dict[str, str]):
        # initial message input for LLM, further messages will be added on to this in the loop
        self._message_history.append(user_task)

        # LLM reasoning loop
        curr_iteration = 0
        while True:
            curr_iteration += 1
            if curr_iteration >= self._max_iter:
                break

            # generate LLM response to input
            llm_response = ollama.chat(
                model=self._model,
                messages=self._message_history,
                tools=self._llm_tools,
                think=True
            )

            # add assistant message
            self._message_history.append(llm_response.message)

            # if the LLM did not call any tool end process
            if not llm_response.message.tool_calls:
                break

            # if a tool is needed to complete the task, use tools
            for my_call in llm_response.message.tool_calls:
                my_tool_name = my_call.function.name
                my_tool_args = my_call.function.arguments

                try:
                    if not (my_tool_name in self._tool_dispatch):
                        return ValueError(f"Unknown tool: {my_tool_name}")
                    # tool's function
                    tool_func = self._tool_dispatch[my_tool_name]
                    # validate arguments
                    signature = inspect.signature(tool_func)
                    signature.bind(**my_tool_args)
                    # execute tool
                    result = tool_func(**my_tool_args)

                except Exception as e:
                    result = f"Tool execution failed: {type(e).__name__}: {e}"

                # add tool output to messages
                tool_response = {"role": "tool", "tool_name": my_tool_name, "content": result}
                self._message_history.append(tool_response)

    def get_response(self) -> str:
        return self._message_history[-1].content

    def show_message_history(self):
        for element in self._message_history:
            print(element, "\n")


if __name__ == "__main__":
    main()
