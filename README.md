<div align="center">

<img src="assets/genai-portfolio-banner.png" width="100%" alt="GenAI and Agentic AI Portfolio Banner">

# Generative AI & Agentic AI Projects

**20 Jupyter Notebooks | LangChain | LangGraph | RAG | AI Agents**

</div>


# 🤖 Generative AI & Agentic Systems Portfolio (LangChain + LangGraph + RAG)

A comprehensive collection of **Agentic AI applications, RAG pipelines, SQL & Search agents, and 20 hands-on LangChain & LangGraph notebooks** — culminating in a flagship **Multi-Agent Blog Generator** with self-correction loops and Human-in-the-Loop (HITL) checkpoints.

---

## 🌟 Flagship Project

### ✍️ Multi-Agent Blog Generator (`note books/blog_generator_agent/`)
An autonomous & Human-in-the-Loop editorial pipeline built with **LangGraph (`StateGraph`)**, **Groq LLMs**, **Pydantic**, and **Streamlit**:
- **5 Specialized Agents**: `Researcher → Writer → Critic → Editor → SEO Publisher`
- **Evaluator-Optimizer Loop**: Critic scores drafts (`1–10`) with structured Pydantic validation and triggers bounded revisions (`max_revisions`) when `score < 8`
- **Human-in-the-Loop (HITL)**: Checkpointed `interrupt()` & `Command(resume=...)` review gates via `InMemorySaver`
- **Live Grounding + UI + Tests**: Optional Google Serper / Wikipedia research, Streamlit web app, CLI Markdown exporter, and offline unit tests

👉 See [`note books/blog_generator_agent/README.md`](note%20books/blog_generator_agent/README.md) for setup and architecture details.

---

## 🚀 End-to-End Applications (`apps/`)

| App | Description |
|---|---|
| [`1_qna_bot.py`](apps/1_qna_bot.py) | Streamlit Q&A chatbot powered by LangChain & Google Gemini |
| [`2_google_agent.py`](apps/2_google_agent.py) | Memory-enabled Google Search CLI agent using Groq & Serper |
| [`3_qna_bot_with_groq.py`](apps/3_qna_bot_with_groq.py) | Streaming Streamlit Q&A agent powered by Groq & Google Serper |
| [`4_sql_agent.py`](apps/4_sql_agent.py) | Natural-language SQLite task manager agent using `SQLDatabaseToolkit` |
| [`5_rag_agent.py`](apps/5_rag_agent.py) | Streamlit RAG PDF Q&A Assistant with `InMemoryVectorStore` & Gemini embeddings |
| [`6_langgraph_qna_bot.py`](apps/6_langgraph_qna_bot.py) | Stateful LangGraph conversational bot with `InMemorySaver` memory |

---

## 📓 Progressive Learning Notebooks (`note books/`)

- **LangChain Foundations (`1–7`)**: OpenAI/Ollama/Groq integration, prompt chains, memory, structured outputs, and streaming responses
- **Tool-Using Agents (`8–9`)**: Basic agents & Google Search tool calling
- **RAG Engineering (`10–14`)**: Document loaders, text splitters, vector embeddings (ChromaDB), PDF Q&A bot, and RAG agents
- **Validation & LangGraph (`15–20`)**: Pydantic validation, `StateGraph` workflows, stateful Q&A, multi-agent routing, RAG with LangGraph, and Human-in-the-Loop (`interrupt` / `Command`)

---

## 🛠️ Quick Setup

```bash
# 1. Create & activate virtual environment
python -m venv env
# Windows: env\Scripts\activate  |  Linux/Mac: source env/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your API keys in a root .env file
# GROQ_API_KEY=...
# OPENAI_API_KEY=... (optional for OpenAI notebooks)
# SERPER_API_KEY=... (optional for live web search)
```

---

## 🧰 Tech Stack

`Python` · `LangGraph` · `LangChain` · `Groq` · `OpenAI` · `Pydantic` · `ChromaDB` · `Streamlit` · `SQLite`
