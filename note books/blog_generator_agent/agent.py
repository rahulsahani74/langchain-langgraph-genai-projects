import importlib
import json
import os
import re
from typing import Tuple, Type, TypeVar

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langgraph.types import interrupt
from pydantic import BaseModel

try:
    from .state import BlogState, CritiqueResult, SEOMetadata
except ImportError:
    from state import BlogState, CritiqueResult, SEOMetadata

load_dotenv()

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


def get_llm(model_name: str = DEFAULT_MODEL, temperature: float = 0.5) -> ChatGroq:
    """Initialize and return a configured ChatGroq LLM instance."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Set it in your .env file or environment variables."
        )
    return ChatGroq(model=model_name, temperature=temperature, api_key=api_key)


def _invoke_structured(
    prompt: ChatPromptTemplate,
    variables: dict,
    schema: Type[T],
    temperature: float = 0.2,
) -> T:
    """Invoke LLM with structured output, falling back to JSON extraction if needed."""
    llm = get_llm(temperature=temperature)
    try:
        structured_llm = llm.with_structured_output(schema)
        result = (prompt | structured_llm).invoke(variables)
        if isinstance(result, schema):
            return result
    except Exception:
        pass

    # Fallback: ask for strict JSON and parse manually
    raw_response = (prompt | llm).invoke(variables).content
    json_match = re.search(r"\{.*\}", raw_response, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group(0))
            return schema.model_validate(data)
        except Exception:
            pass
    return schema()


def gather_research_context(topic: str, enabled: bool = True) -> Tuple[str, list[str]]:
    """Optionally enrich research using live Google Search (Serper) or Wikipedia."""
    if not enabled:
        return "Live web search disabled by user.", []

    sources: list[str] = []
    context_parts: list[str] = []

    if os.getenv("SERPER_API_KEY"):
        try:
            utilities = importlib.import_module("langchain_community.utilities")
            serper_cls = getattr(utilities, "GoogleSerperAPIWrapper")
            search = serper_cls()
            snippet = search.run(f"{topic} latest trends statistics examples")
            if snippet:
                context_parts.append(f"[Web Search Snippets]\n{snippet}")
                sources.append("Google Search (Serper)")
        except Exception as exc:
            context_parts.append(f"[Web Search unavailable: {exc}]")

    if not sources:
        try:
            wikipedia = importlib.import_module("wikipedia")
            results = wikipedia.search(topic, results=2)
            for page_title in results[:1]:
                summary = wikipedia.summary(page_title, sentences=4, auto_suggest=False)
                context_parts.append(f"[Wikipedia: {page_title}]\n{summary}")
                sources.append(f"Wikipedia: {page_title}")
        except Exception:
            pass

    if not context_parts:
        return "No external web sources fetched; rely on domain knowledge.", sources
    return "\n\n".join(context_parts), sources


# ---------------------------------------------------------------------------
# Prompt Templates
# ---------------------------------------------------------------------------

RESEARCHER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are a Senior Research Strategist. Given a blog topic, target audience, "
            "and tone, produce a clear, structured research brief.\n"
            "Include:\n"
            "1. A compelling angle or hook tailored to the audience\n"
            "2. 5-7 key talking points with concrete facts, examples, or takeaways\n"
            "3. Recommended H2 section outline for the writer\n"
            "4. Common misconceptions or pitfalls to address\n"
            "Be concise and use clean Markdown bullet points. Do NOT write the full blog."
        ),
    ),
    (
        "user",
        (
            "Topic: {title}\n"
            "Target Audience: {audience}\n"
            "Tone: {tone}\n"
            "External Context:\n{web_context}\n\n"
            "Revision Feedback (if any): {research_feedback}\n\n"
            "Create the structured research brief now."
        ),
    ),
])


WRITER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are an expert Technical & Editorial Blog Writer. Transform the research brief "
            "into a high-impact, engaging Markdown blog post.\n"
            "Guidelines:\n"
            "- Start with a strong, curiosity-driven hook and a compelling H1 title.\n"
            "- Use clear H2/H3 subheadings, short readable paragraphs, and bullet lists.\n"
            "- Include concrete examples, analogies, or code/architecture takeaways where relevant.\n"
            "- End with a crisp conclusion and actionable takeaway.\n"
            "- Strictly incorporate any revision feedback provided."
        ),
    ),
    (
        "user",
        (
            "Topic: {title}\n"
            "Target Audience: {audience}\n"
            "Tone: {tone}\n"
            "Target Word Count: ~{target_word_count} words\n\n"
            "Research Brief:\n{research}\n\n"
            "Previous Draft (if revising):\n{previous_draft}\n\n"
            "Revision Feedback to Apply:\n{draft_feedback}\n\n"
            "Write the complete Markdown blog draft now."
        ),
    ),
])


CRITIC_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are a Strict Editorial Quality Reviewer. Evaluate the blog draft against the "
            "topic, target audience, tone, and target word count.\n"
            "Score from 1 to 10:\n"
            "- 8-10: Publication-ready (set approved=true)\n"
            "- 1-7: Needs revision (set approved=false and give specific actionable feedback)\n"
            "Return ONLY a JSON object matching the schema: "
            "score (int), approved (bool), strengths (list[str]), "
            "improvements (list[str]), feedback_summary (str)."
        ),
    ),
    (
        "user",
        (
            "Topic: {title}\n"
            "Target Audience: {audience}\n"
            "Tone: {tone}\n"
            "Target Word Count: ~{target_word_count} words\n\n"
            "Blog Draft:\n{draft}"
        ),
    ),
])


EDITOR_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are a Lead Copy Editor. Polish the approved draft into a publication-ready "
            "Markdown article.\n"
            "Focus on:\n"
            "- Crisp transitions, active voice, and tight sentence structure\n"
            "- Consistent Markdown formatting (H1 title, H2/H3 sections, bold key phrases)\n"
            "- Grammar, flow, and zero fluff\n"
            "Return ONLY the final polished Markdown blog post."
        ),
    ),
    (
        "user",
        (
            "Topic: {title}\n"
            "Target Audience: {audience}\n"
            "Tone: {tone}\n\n"
            "Draft to Polish:\n{draft}"
        ),
    ),
])


SEO_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are an SEO & Content Distribution Specialist. Given the final blog post, "
            "generate structured SEO metadata and a high-engagement LinkedIn post to promote it.\n"
            "Return ONLY a JSON object matching the schema: "
            "seo_title, meta_description, slug, keywords (list of 5-8 strings), linkedin_post."
        ),
    ),
    (
        "user",
        (
            "Topic: {title}\n"
            "Target Audience: {audience}\n\n"
            "Final Blog:\n{final_blog}"
        ),
    ),
])


# ---------------------------------------------------------------------------
# LangGraph Node Functions
# ---------------------------------------------------------------------------

def researcher_node(state: BlogState) -> dict:
    """Gather optional external context and synthesize a structured research brief."""
    web_context, sources = gather_research_context(state.title, enabled=state.use_web_search)
    llm = get_llm(temperature=0.4)
    chain = RESEARCHER_PROMPT | llm

    response = chain.invoke({
        "title": state.title,
        "audience": state.audience,
        "tone": state.tone,
        "web_context": web_context,
        "research_feedback": state.research_feedback or "None",
    })

    log_entry = (
        f"[Researcher] Generated research brief"
        + (f" using {', '.join(sources)}" if sources else " using LLM knowledge")
        + (" (applied human feedback)" if state.research_feedback else "")
        + "."
    )

    return {
        "research": response.content,
        "research_sources": sources,
        "research_feedback": "",
        "logs": state.logs + [log_entry],
    }


def human_research_review_node(state: BlogState) -> dict:
    """Pause execution for human review of the research brief."""
    feedback = interrupt({
        "stage": "research_review",
        "research": state.research,
        "question": "Approve research brief ('approve'/'yes') or enter feedback to refine it:",
    })

    fb = (feedback or "").strip()
    if fb.lower() in {"", "approve", "approved", "ok", "yes", "y", "lgtm"}:
        return {
            "research_feedback": "",
            "logs": state.logs + ["[Human Review - Research] Approved research brief."],
        }
    return {
        "research_feedback": fb,
        "logs": state.logs + [f"[Human Review - Research] Requested revision: {fb}"],
    }


def writer_node(state: BlogState) -> dict:
    """Draft or revise the blog post based on the research brief and feedback."""
    llm = get_llm(temperature=0.65)
    chain = WRITER_PROMPT | llm

    is_revision = bool(state.draft and state.draft_feedback)
    response = chain.invoke({
        "title": state.title,
        "audience": state.audience,
        "tone": state.tone,
        "target_word_count": state.target_word_count,
        "research": state.research,
        "previous_draft": state.draft if is_revision else "None (initial draft)",
        "draft_feedback": state.draft_feedback or "None",
    })

    new_revision_count = state.revision_count + 1 if is_revision else state.revision_count
    log_entry = (
        f"[Writer] {'Revised' if is_revision else 'Created initial'} blog draft "
        f"(revision #{new_revision_count})."
    )

    return {
        "draft": response.content,
        "draft_feedback": "",
        "revision_count": new_revision_count,
        "logs": state.logs + [log_entry],
    }


def critic_node(state: BlogState) -> dict:
    """Evaluate the draft quality and decide whether another revision is needed."""
    critique = _invoke_structured(
        CRITIC_PROMPT,
        {
            "title": state.title,
            "audience": state.audience,
            "tone": state.tone,
            "target_word_count": state.target_word_count,
            "draft": state.draft,
        },
        CritiqueResult,
        temperature=0.2,
    )

    # Approve automatically if score >= 8 or max revisions reached
    can_revise = state.revision_count < state.max_revisions
    needs_revision = (not critique.approved or critique.score < 8) and can_revise

    feedback = ""
    if needs_revision:
        improvements_text = "; ".join(critique.improvements) if critique.improvements else ""
        feedback = critique.feedback_summary or improvements_text or "Improve depth, structure, and clarity."

    log_entry = (
        f"[Critic] Scored draft {critique.score}/10 | "
        + ("Routing back to Writer for revision." if needs_revision else "Approved for next stage.")
    )

    return {
        "quality_score": critique.score,
        "critique": critique,
        "draft_feedback": feedback,
        "logs": state.logs + [log_entry],
    }


def human_draft_review_node(state: BlogState) -> dict:
    """Pause execution for human approval or revision instructions on the draft."""
    feedback = interrupt({
        "stage": "draft_review",
        "draft": state.draft,
        "quality_score": state.quality_score,
        "question": "Approve blog draft ('approve'/'yes') or enter edits for the Writer:",
    })

    fb = (feedback or "").strip()
    if fb.lower() in {"", "approve", "approved", "ok", "yes", "y", "lgtm"}:
        return {
            "draft_feedback": "",
            "logs": state.logs + ["[Human Review - Draft] Approved draft for final editing."],
        }
    return {
        "draft_feedback": fb,
        "logs": state.logs + [f"[Human Review - Draft] Requested edits: {fb}"],
    }


def editor_node(state: BlogState) -> dict:
    """Polish the approved draft into the final publication-ready blog post."""
    llm = get_llm(temperature=0.3)
    chain = EDITOR_PROMPT | llm

    response = chain.invoke({
        "title": state.title,
        "audience": state.audience,
        "tone": state.tone,
        "draft": state.draft,
    })

    return {
        "final_blog": response.content,
        "logs": state.logs + ["[Editor] Polished final blog post."],
    }


def seo_publisher_node(state: BlogState) -> dict:
    """Generate SEO metadata and a ready-to-share LinkedIn promotional post."""
    seo = _invoke_structured(
        SEO_PROMPT,
        {
            "title": state.title,
            "audience": state.audience,
            "final_blog": state.final_blog,
        },
        SEOMetadata,
        temperature=0.3,
    )

    return {
        "seo_metadata": seo,
        "logs": state.logs + ["[SEO Publisher] Generated SEO metadata and LinkedIn promo post."],
    }
