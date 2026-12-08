from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file


from langchain_google_genai import ChatGoogleGenerativeAI
import streamlit as st

llm = ChatGoogleGenerativeAI(model = "gemini-3.5-flash-lite")

st.title("🤖 AskBuddy - AI QnA Bot")
st.markdown("My QnA Bot with Langchain and Google Gemini !")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    role = message["role"]
    text = message["text"]
    st.chat_message(role).markdown(text)


query = st.chat_input("Ask me anything...")

if query:
    st.session_state.messages.append({"role": "user", "text": query})
    st.chat_message("user").markdown(query)
    res = llm.invoke(query)
    st.chat_message("AI").markdown(res.text)
    st.session_state.messages.append({"role": "AI", "text": res.text})
