from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from tavily import TavilyClient

load_dotenv()
tavily = TavilyClient()


@tool
def search(query: str) -> str:
    """Search the information on the internet using the web search.

    Args:
        query: The query to search for.

    Returns:
        The search results.
    """
    print(f"Searching for {query}")
    return tavily.search(query=query)


llm = ChatGroq(model="openai/gpt-oss-20b")
tools = [search]
agent = create_agent(model=llm, tools=tools)


def main():
    message = input("Enter a message: ")
    result = agent.invoke({"messages": [HumanMessage(content=message)]})
    print(result)


if __name__ == "__main__":
    main()