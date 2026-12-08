# ✍️ Multi-Agent Blog Generator with LangGraph (Self-Correction & Human-in-the-Loop)

An end-to-end **multi-agent editorial pipeline** built with **LangGraph**, **LangChain**, **Groq LLMs**, **Pydantic**, and **Streamlit**.  
It orchestrates specialized AI agents (**Researcher → Writer → Critic → Editor → SEO Publisher**) with bounded **self-correction loops**, **structured Pydantic outputs**, optional **live web/Wikipedia grounding**, and **Human-in-the-Loop (HITL)** checkpoints via LangGraph `interrupt()` and `InMemorySaver`.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    S((START)) --> R[Researcher Agent]
    R -->|HITL On| HR[Human Research Review]
    HR -->|Feedback| R
    HR -->|Approve| W[Writer Agent]
    R -->|HITL Off| W
    W --> C[Critic Agent\nStructured Score 1-10]
    C -->|Score < 8 & Revisions Left| W
    C -->|Approved & HITL On| HD[Human Draft Review]
    HD -->|Edits| W
    HD -->|Approve| E[Editor Agent]
    C -->|Approved & HITL Off| E
    E --> SEO[SEO & LinkedIn Publisher]
    SEO --> F((END))
```

---

## ✨ Key Features

- **5 Specialized Agents**:
  1. **Researcher Agent**: Synthesizes a structured brief (hook, key points, H2 outline) optionally enriched with **Google Serper** or **Wikipedia**.
  2. **Writer Agent**: Produces long-form Markdown articles tailored to audience, tone, and target word count.
  3. **Critic Agent (Evaluator-Optimizer Pattern)**: Scores drafts (`1–10`) using Pydantic [`CritiqueResult`](state.py) and triggers bounded auto-revisions (`max_revisions`) if quality `< 8`.
  4. **Editor Agent**: Polishes grammar, flow, active voice, and Markdown formatting.
  5. **SEO & Publisher Agent**: Generates structured [`SEOMetadata`](state.py) (`seo_title`, `meta_description`, `slug`, `keywords`) and a ready-to-share **LinkedIn promo post**.
- **Human-in-the-Loop (HITL)**: Uses LangGraph `interrupt()` + `Command(resume=...)` + `InMemorySaver` checkpointer so humans can review/steer both the research brief and the draft.
- **Dual Interfaces**: Run via **Streamlit Web UI** (`app.py`) or **CLI** (`main.py`) with automatic `.md` export.
- **Observability**: Step-by-step execution trace logs stored in [`BlogState`](state.py).

---

## 📂 Project Structure

```text
blog_generator_agent/
├── state.py            # Pydantic state & structured output schemas (BlogState, CritiqueResult, SEOMetadata)
├── agent.py            # Prompts, live context helpers, and LangGraph agent nodes
├── graph.py            # LangGraph StateGraph builder (Autonomous & HITL modes)
├── main.py             # CLI runner with Markdown + SEO export
├── app.py              # Interactive Streamlit web application
├── tests/
│   └── test_workflow.py # Offline unit tests (mocked LLM & HITL interrupt/resume)
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
└── .gitignore          # Git ignore rules
```

---

## 🚀 Quick Start

### 1. Clone & Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and add your Groq API key:
```bash
cp .env.example .env
```
```env
GROQ_API_KEY=your_groq_api_key_here
# Optional:
GROQ_MODEL=openai/gpt-oss-20b
SERPER_API_KEY=your_serper_api_key_here
```

### 3. Run the Streamlit Web App
```bash
python -m streamlit run app.py
```

### 4. Or Run via CLI
Autonomous mode:
```bash
python main.py --title "Building Production Multi-Agent Systems with LangGraph" --audience "AI Engineers"
```
Human-in-the-Loop mode:
```bash
python main.py --title "RAG vs Fine-Tuning in 2026" --hitl
```
Generated blogs are saved in `outputs/<slug>.md`.

### 5. Run Offline Unit Tests
```bash
python -m unittest discover -s tests -v
```

---

## 🛠️ Tech Stack

- **Orchestration**: LangGraph (`StateGraph`, conditional edges, `interrupt`, `Command`, `InMemorySaver`)
- **LLM Framework**: LangChain (`ChatPromptTemplate`, `with_structured_output`)
- **Inference**: Groq (`ChatGroq`)
- **Validation**: Pydantic v2
- **Frontend**: Streamlit
