import os
from operator import itemgetter
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
load_dotenv()

print("Loading environment variables...")

embaddings = OpenAIEmbeddings()
llm = ChatOpenAI(model= "gpt-3.5-turbo", temperature=0, openai_api_key=os.environ.get("OPENAI_API_KEY"))
vector_store = PineconeVectorStore.from_existing_index(
    embedding=embaddings,
    index_name=os.environ.get("INDEX_NAME")
)
retriever = vector_store.as_retriever(search_kwargs={"k": 3})
prompt_template  = ChatPromptTemplate.from_template(
"""You are a helpful assistant that answers questions based on the following
context:{context}
Question: {question}
provide a detailed answer:""")

def format_docs(docs):
    """Formats the retrieved documents into a string."""
    return "\n\n".join(doc.page_content for doc in docs)

def answer_question(question):
    """Answers a question using the retrieved documents."""
    docs = retriever.get_relevant_documents(question)
    context = format_docs(docs)
    prompt = prompt_template.format(context=context, question=question)
    response = llm(prompt)
    return response.content    


# Implementatoin 2: with LCEL(LangChain Execution Language)
def create_retrieval_chain_with_lcel():
    """
    Create a retrieval chain using LCEL (LangChain Expression Language).
    Returns a chain that can be invoked with {"question": "..."}

    Advantages over non-LCEL approach:
    - Declarative and composable: Easy to chain operations with pipe operator (|)
    - Built-in streaming: chain.stream() works out of the box
    - Built-in async: chain.ainvoke() and chain.astream() available
    - Batch processing: chain.batch() for multiple inputs
    - Type safety: Better integration with LangChain's type system
    - Less code: More concise and readable
    - Reusable: Chain can be saved, shared, and composed with other chains
    - Better debugging: LangChain provides better observability tools
    """
    retrieval_chain = (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )
    return retrieval_chain

if __name__ == "__main__":
    print("Retrieving relevant documents from Pinecone...")
    question = "what is promotion T&C of the company?"
    chain_with_lcel = create_retrieval_chain_with_lcel()
    answer = chain_with_lcel.invoke({"question": question})
    print(f"Question: {question}")
    print(f"Answer: {answer}")