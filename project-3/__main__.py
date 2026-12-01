from src.model import ExploratoryDataAnalyst


def main():
    # initialize agent
    my_agent = ExploratoryDataAnalyst()

    # Agent running loop
    while True:
        # extract user input
        user_input = input("[ ] User (exit with \"bye\"): ")
        if user_input.lower() == "bye":
            break
        # task defined by user
        user_task = {"role": "user", "content": user_input}
        # run LLM-based agent
        agent_reply = my_agent.generate(user_task=user_task)
        print(agent_reply)


if __name__ == "__main__":
    main()
