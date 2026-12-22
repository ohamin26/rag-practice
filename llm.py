from collections.abc import Iterator
from functools import cache

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langsmith import Client

@cache
def get_llm(model: str = "gpt-6-luna"):
    return ChatOpenAI(model=model, streaming=True)

@cache
def get_prompt():
    return Client().pull_prompt("rlm/rag-prompt", dangerously_pull_public_prompt=True)

@cache
def get_retriever(cnt: int = 3):
    database = PineconeVectorStore.from_existing_index(
        index_name="tax-index",
        embedding=OpenAIEmbeddings(model="text-embedding-3-large"),
    )
    return database.as_retriever(search_kwargs={"k": cnt})

def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in docs)

def get_ai_message(state: MessagesState) -> MessagesState:
    messages = state["messages"]
    question = str(messages[-1].text)
    docs = get_retriever().invoke(question)
    prompt = get_prompt().invoke({"context": format_docs(docs), "question": question})

    # 현재 질문은 이미 프롬프트에 포함되어 있어 이전 대화만 앞에 붙인다.
    answer = get_llm().invoke([*messages[:-1], *prompt.to_messages()])
    # 스트리밍이 끝나면 완성된 답변 한 건만 대화 기록에 추가한다.
    return {"messages": [answer]}

def build_graph():
    graph = StateGraph(MessagesState)
    graph.add_node("answer", get_ai_message)
    graph.add_edge(START, "answer")
    graph.add_edge("answer", END)
    return graph.compile(checkpointer=InMemorySaver())

def stream_answer(
    graph: CompiledStateGraph[MessagesState], question: str, config: RunnableConfig
) -> Iterator[str]:
    events = graph.stream(
        {"messages": [HumanMessage(content=question)]},
        config=config,
        stream_mode="messages",
        version="v2",
    )
    for event in events:
        if event["type"] != "messages":
            continue
        message, metadata = event["data"]
        if metadata.get("langgraph_node") == "answer" and isinstance(message, AIMessage):
            if text := message.text:
                yield str(text)
