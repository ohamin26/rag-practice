from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig

from llm import build_graph, stream_answer

load_dotenv()

st.set_page_config(page_title="소득세 챗봇", page_icon="🤖")

st.title("🤖 소득세 챗봇")
st.caption("소득세에 대해 궁금한 점을 물어보세요.")

@st.cache_resource(scope="session", show_spinner=False)
def get_graph():
    return build_graph()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = uuid4().hex

graph = get_graph()
config: RunnableConfig = {"configurable": {"thread_id": st.session_state.thread_id}}
snapshot = graph.get_state(config)

for message in snapshot.values.get("messages", []):
    role = "user" if message.type == "human" else "assistant"
    with st.chat_message(role):
        st.markdown(str(message.text))

question = st.chat_input(
    "소득세 관련 질문을 입력하세요", key="question", submit_mode="disable"
)
if question:
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("답변을 생성하는 중입니다"):
            st.write_stream(stream_answer(graph, question, config))
