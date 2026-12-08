
from dotenv import load_dotenv
import streamlit
load_dotenv()


from langchain_community.document_loaders import PyPDFLoader, PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import InMemoryVectorStore
from langchain.agents import create_agent
from langchain_community.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
import streamlit as st

st.set_page_config(page_title="RAG PDF Q&A Assistant", page_icon="📄")

st.subheader("📄 RAG PDF Q&A Assistant")
st.caption("Upload one or more PDFs and ask questions about them")


## data in st session 

if "documents_uploaded" not in st.session_state:
    st.session_state.documents_uploaded = False

if "agent" not in st.session_state:
    st.session_state.agent = None
            
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "messages" not in st.session_state:
    st.session_state.messages = []


def process_document(path):


    # Load the Document
    loader = PyPDFDirectoryLoader(path)
    docs = loader.load()


    # Split the Document into Chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = splitter.split_documents(docs)

    # embeddings and vectorstore DB

    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    vector_db = InMemoryVectorStore.from_documents(
        documents=docs, 
        embedding=embeddings
    )



    # Create a agent - tools, llm, prompt

    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

    @tool
    def retrieve_context(query: str):
        """Retrieve documents relevant to a query from the knowledge base."""
        context = ""

        docs = vector_db.similarity_search(query=query, k=3)
        for doc in docs:
            context = doc.page_content + "\n"
            
        return context

    System_prompt = """
    You are a helpful assistant that can answer questions using retrieved context 
    My knowledge base consists of the details from the uploaded document.
    Always use the retrieve_context tool for question requring external knowledge.
    """


    memory = InMemorySaver()


    agent = create_agent(
        model=llm,
        tools=[retrieve_context],
        system_prompt=System_prompt,
        checkpointer=memory
    )


    st.session_state.agent = agent
    st.session_state.documents_uploaded = True


## upload ui
if not st.session_state.documents_uploaded:
    uploaded = st.file_uploader(label="Select PDF Files", type=["pdf"], accept_multiple_files=True)
    if uploaded:
        with st.spinner("Processing..."):
            path = "../doc_files/"
            for file in uploaded:
                with open(path + file.name, "wb") as f:
                    f.write(file.getvalue())

            process_document(path)   
            st.rerun()     



## chat ui

if st.session_state.documents_uploaded and st.session_state.agent:
    for message in st.session_state.messages:
        role = message.get("role")
        content = message.get("content")
        st.chat_message(role).markdown(content)

    query = st.chat_input("Ask me anything about the uploaded documents ?")
    if query:
        st.session_state.messages.append({"role": "user", "content": query})

        st.chat_message("user").markdown(query)
        response = st.session_state.agent.invoke(
            {"messages": [{"role": "user", "content": query}]},
            {"configurable": {"thread_id": 1}}
        )

        answer = response["messages"][-1].text
        st.chat_message("ai").markdown(answer)
        st.session_state.messages.append({"role": "ai", "content": answer})
    
                