import ollama
import inspect
from src.agent_tools import parse_file, describe_dataframe


class ExploratoryDataAnalyst:
    def __init__(self):
        # LLM model
        self._model = "qwen3.5:0.8b"
        # LLM "personality"
        self._llm_task = {
        "role": "system",
        "content": "You are an LLM part of an Agent. Your expertise is scientific research."
    }
        # tools at LLM's disposal
        self._llm_tools = [parse_file, describe_dataframe]
        self._tool_dispatch = {t.__name__ for t in self._llm_tools}
        print(self._tool_dispatch)

    def generate(self, user_task: dict[str, str]):
        # initial message input for LLM, further messages will be added on to this in the loop
        my_message_history = [self._llm_task, user_task]

        # LLM reasoning loop
        while True:
            # generate LLM response to input
            llm_response = ollama.chat(
                model=self._model,
                messages=my_message_history,
                tools=self._llm_tools,
                think=True
            )

            # add assistant message
            my_message_history.append(llm_response.message)

            # if we are at the end of the tool calling process return output
            if not llm_response.message.tool_calls:
                return llm_response.message.content

            # if a tool is needed to complete the task, use tools
            for my_call in llm_response.message.tool_calls:
                my_tool_name = my_call.function.name
                my_tool_args = my_call.function.arguments

                try:
                    if my_tool_name in self._llm_tools:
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
                my_message_history.append({"role": "tool", "tool_name": my_tool_name, "content": result})
