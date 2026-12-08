from typing import Literal, Optional

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

try:
    from .agent import (
        critic_node,
        editor_node,
        human_draft_review_node,
        human_research_review_node,
        researcher_node,
        seo_publisher_node,
        writer_node,
    )
    from .state import BlogState
except ImportError:
    from agent import (
        critic_node,
        editor_node,
        human_draft_review_node,
        human_research_review_node,
        researcher_node,
        seo_publisher_node,
        writer_node,
    )
    from state import BlogState


def route_after_research_review(state: BlogState) -> Literal["researcher", "writer"]:
    """Route back to Researcher if human requested changes, otherwise move to Writer."""
    return "researcher" if state.research_feedback else "writer"


def route_after_critic_auto(state: BlogState) -> Literal["writer", "editor"]:
    """Route back to Writer if Critic flagged revisions, otherwise move to Editor."""
    return "writer" if state.draft_feedback else "editor"


def route_after_critic_hitl(
    state: BlogState,
) -> Literal["writer", "human_draft_review"]:
    """Route back to Writer on auto-revision, otherwise pause for human draft review."""
    return "writer" if state.draft_feedback else "human_draft_review"


def route_after_draft_review(state: BlogState) -> Literal["writer", "editor"]:
    """Route back to Writer if human requested edits, otherwise move to Editor."""
    return "writer" if state.draft_feedback else "editor"


def build_graph(
    human_in_the_loop: bool = False,
    checkpointer: Optional[InMemorySaver] = None,
):
    """Build and compile the multi-agent blog generator LangGraph workflow.

    Args:
        human_in_the_loop: When True, adds interrupt-based human review checkpoints
            after the Researcher and Critic stages.
        checkpointer: Optional LangGraph checkpointer. Required for HITL; defaults
            to InMemorySaver() when human_in_the_loop=True.
    """
    builder = StateGraph(BlogState)

    # Core Agent Nodes
    builder.add_node("researcher", researcher_node)
    builder.add_node("writer", writer_node)
    builder.add_node("critic", critic_node)
    builder.add_node("editor", editor_node)
    builder.add_node("seo_publisher", seo_publisher_node)

    builder.add_edge(START, "researcher")

    if human_in_the_loop:
        builder.add_node("human_research_review", human_research_review_node)
        builder.add_node("human_draft_review", human_draft_review_node)

        builder.add_edge("researcher", "human_research_review")
        builder.add_conditional_edges(
            "human_research_review",
            route_after_research_review,
            {"researcher": "researcher", "writer": "writer"},
        )
        builder.add_edge("writer", "critic")
        builder.add_conditional_edges(
            "critic",
            route_after_critic_hitl,
            {"writer": "writer", "human_draft_review": "human_draft_review"},
        )
        builder.add_conditional_edges(
            "human_draft_review",
            route_after_draft_review,
            {"writer": "writer", "editor": "editor"},
        )
    else:
        builder.add_edge("researcher", "writer")
        builder.add_edge("writer", "critic")
        builder.add_conditional_edges(
            "critic",
            route_after_critic_auto,
            {"writer": "writer", "editor": "editor"},
        )

    builder.add_edge("editor", "seo_publisher")
    builder.add_edge("seo_publisher", END)

    active_checkpointer = checkpointer or (InMemorySaver() if human_in_the_loop else None)
    return builder.compile(checkpointer=active_checkpointer)


# Pre-compiled convenience graphs
auto_graph = build_graph(human_in_the_loop=False)
hitl_graph = build_graph(human_in_the_loop=True)
