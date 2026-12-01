import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import streamlit as st
from agent import OPENROUTER_MODEL, build_crew, crew

st.title("🛒 E-commerce Order Assistant")
st.write("Ask about any order. Example: *Where is my order ORD1003?* or *Show all orders of Priya Sharma*")

with st.sidebar:
    st.caption(f"Model: `{OPENROUTER_MODEL}` (OpenRouter)")
    env_key = os.getenv("OPENROUTER_API_KEY", "")
    if not env_key:
        api_key_input = st.text_input(
            "OpenRouter API Key",
            type="password",
            help="Get a free key at openrouter.ai/keys or set OPENROUTER_API_KEY in .env",
        )
    else:
        api_key_input = env_key

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

question = st.chat_input("Ask about your order...")

if question:
    if not api_key_input:
        st.warning("Please enter your OpenRouter API key in the sidebar (or set `OPENROUTER_API_KEY` in `.env`).")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Checking the order database..."):
            active_crew = crew if (crew is not None and api_key_input == os.getenv("OPENROUTER_API_KEY")) else build_crew(api_key=api_key_input)
            result = active_crew.kickoff(inputs={"question": question})
            answer = result.raw
        st.write(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
