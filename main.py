from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

load_dotenv()


def main():
    information = input("Enter the name of the person: ")
    prompt = PromptTemplate(
        input_variables=["information"],
        template="Write a short bio of {information} only in 2 lines summary and shortkeywords. and also the link of wikipedia page from where you taking information from wikipedia",
    )
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.0)
    chain = prompt | llm
    result = chain.invoke({"information": information})
    print(result.content)


if __name__ == "__main__":
    main()