import sys
from pathlib import Path
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command

# Ensure parent package directory is importable when run directly
PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import agent  # noqa: E402
from graph import (  # noqa: E402
    build_graph,
    route_after_critic_auto,
    route_after_critic_hitl,
    route_after_draft_review,
    route_after_research_review,
)
from state import BlogState, CritiqueResult, SEOMetadata  # noqa: E402


class TestRoutingAndState(unittest.TestCase):
    def test_state_defaults(self):
        state = BlogState(title="LangGraph Guide")
        self.assertEqual(state.title, "LangGraph Guide")
        self.assertEqual(state.revision_count, 0)
        self.assertEqual(state.max_revisions, 2)
        self.assertEqual(state.logs, [])

    def test_routing_helpers(self):
        self.assertEqual(
            route_after_research_review(BlogState(research_feedback="Add stats")),
            "researcher",
        )
        self.assertEqual(
            route_after_research_review(BlogState(research_feedback="")),
            "writer",
        )
        self.assertEqual(
            route_after_critic_auto(BlogState(draft_feedback="Too short")),
            "writer",
        )
        self.assertEqual(
            route_after_critic_auto(BlogState(draft_feedback="")),
            "editor",
        )
        self.assertEqual(
            route_after_critic_hitl(BlogState(draft_feedback="")),
            "human_draft_review",
        )
        self.assertEqual(
            route_after_draft_review(BlogState(draft_feedback="Rewrite intro")),
            "writer",
        )
        self.assertEqual(
            route_after_draft_review(BlogState(draft_feedback="")),
            "editor",
        )


class TestBlogGeneratorWorkflow(unittest.TestCase):
    def test_autonomous_workflow_with_critic_revision_loop(self):
        fake_llm = RunnableLambda(lambda _: AIMessage(content="# Mocked Markdown Content"))
        critique_calls = {"count": 0}

        def fake_structured(_prompt, _vars, schema, temperature=0.2):
            if schema is CritiqueResult:
                critique_calls["count"] += 1
                if critique_calls["count"] == 1:
                    return CritiqueResult(
                        score=6,
                        approved=False,
                        strengths=["Good hook"],
                        improvements=["Add architecture diagram"],
                        feedback_summary="Add concrete examples and deeper structure.",
                    )
                return CritiqueResult(
                    score=9,
                    approved=True,
                    strengths=["Clear examples", "Strong structure"],
                    improvements=[],
                    feedback_summary="",
                )
            return SEOMetadata(
                seo_title="LangGraph Multi-Agent Guide",
                meta_description="Learn how to build multi-agent workflows with LangGraph.",
                slug="langgraph-multi-agent-guide",
                keywords=["LangGraph", "Multi-Agent", "GenAI"],
                linkedin_post="Check out this LangGraph guide!",
            )

        with (
            patch.object(agent, "get_llm", return_value=fake_llm),
            patch.object(agent, "gather_research_context", return_value=("Context", ["Mock"])),
            patch.object(agent, "_invoke_structured", side_effect=fake_structured),
        ):
            graph = build_graph(human_in_the_loop=False)
            result = graph.invoke(
                BlogState(title="Multi-Agent LangGraph", audience="AI Engineers", max_revisions=2)
            )

        self.assertEqual(result["revision_count"], 1)
        self.assertEqual(result["quality_score"], 9)
        self.assertTrue(result["final_blog"].startswith("# Mocked Markdown Content"))
        self.assertEqual(result["seo_metadata"].slug, "langgraph-multi-agent-guide")
        self.assertGreaterEqual(len(result["logs"]), 6)

    def test_hitl_workflow_interrupt_and_resume(self):
        fake_llm = RunnableLambda(lambda _: AIMessage(content="# Mocked HITL Blog"))

        def fake_structured(_prompt, _vars, schema, temperature=0.2):
            if schema is CritiqueResult:
                return CritiqueResult(score=9, approved=True, strengths=["Great"])
            return SEOMetadata(slug="hitl-blog", seo_title="HITL Blog")

        with (
            patch.object(agent, "get_llm", return_value=fake_llm),
            patch.object(agent, "gather_research_context", return_value=("Context", [])),
            patch.object(agent, "_invoke_structured", side_effect=fake_structured),
        ):
            graph = build_graph(human_in_the_loop=True)
            config = {"configurable": {"thread_id": "test-thread-1"}}

            res = graph.invoke(BlogState(title="HITL Agents"), config=config)
            self.assertIn("__interrupt__", res)
            self.assertEqual(res["__interrupt__"][0].value["stage"], "research_review")

            res = graph.invoke(Command(resume="approve"), config=config)
            self.assertIn("__interrupt__", res)
            self.assertEqual(res["__interrupt__"][0].value["stage"], "draft_review")

            res = graph.invoke(Command(resume="approve"), config=config)
            self.assertNotIn("__interrupt__", res)
            self.assertEqual(res["quality_score"], 9)
            self.assertEqual(res["seo_metadata"].slug, "hitl-blog")


if __name__ == "__main__":
    unittest.main()
