import argparse
from pathlib import Path
import re
import uuid

from dotenv import load_dotenv
from langgraph.types import Command

try:
    from .graph import build_graph
    from .state import BlogState
except ImportError:
    from graph import build_graph
    from state import BlogState

load_dotenv()


def _safe_filename(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return slug or "generated-blog"


def save_output(result: dict, output_dir: Path) -> Path:
    """Save final blog and SEO metadata as a clean Markdown file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    seo = result.get("seo_metadata")
    slug = seo.slug if seo and seo.slug else _safe_filename(result.get("title", "blog"))
    out_path = output_dir / f"{slug}.md"

    sections = []
    if seo:
        keywords = ", ".join(seo.keywords)
        sections.append(
            "---\n"
            f'seo_title: "{seo.seo_title}"\n'
            f'meta_description: "{seo.meta_description}"\n'
            f'slug: "{seo.slug}"\n'
            f'keywords: [{keywords}]\n'
            "---\n"
        )
    sections.append(result.get("final_blog", ""))
    if seo and seo.linkedin_post:
        sections.append("\n\n---\n## LinkedIn Promotional Post\n\n" + seo.linkedin_post)

    out_path.write_text("\n".join(sections), encoding="utf-8")
    return out_path


def run_cli(
    title: str,
    audience: str,
    tone: str,
    word_count: int,
    max_revisions: int,
    hitl: bool,
    web_search: bool,
) -> None:
    graph = build_graph(human_in_the_loop=hitl)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    initial_state = BlogState(
        title=title,
        audience=audience,
        tone=tone,
        target_word_count=word_count,
        max_revisions=max_revisions,
        use_web_search=web_search,
    )

    print(f"\nStarting Blog Generator ({'HITL' if hitl else 'Autonomous'} Mode)...")
    result = graph.invoke(initial_state, config=config)

    while "__interrupt__" in result:
        interrupt_obj = result["__interrupt__"][0]
        payload = interrupt_obj.value
        stage = payload.get("stage", "review")
        print("\n" + "=" * 60)
        print(f"HUMAN REVIEW REQUIRED: {stage}")
        print("=" * 60)
        if "research" in payload:
            print(payload["research"])
        elif "draft" in payload:
            print(f"[Critic Score: {payload.get('quality_score', 'N/A')}/10]\n")
            print(payload["draft"])
        print("=" * 60)
        feedback = input(f"\n{payload.get('question', 'Approve or enter feedback:')} ").strip()
        result = graph.invoke(Command(resume=feedback or "approve"), config=config)

    print("\nExecution Trace:")
    for step in result.get("logs", []):
        print(f"  - {step}")

    print(f"\nFinal Quality Score: {result.get('quality_score', 'N/A')}/10")
    print(f"Revisions Completed: {result.get('revision_count', 0)}")

    saved_path = save_output(result, Path(__file__).resolve().parent / "outputs")
    print(f"\nSaved blog & SEO metadata to: {saved_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Agent LangGraph Blog Generator")
    parser.add_argument("--title", type=str, help="Blog topic or title")
    parser.add_argument("--audience", type=str, default="Software Engineers & AI Builders")
    parser.add_argument("--tone", type=str, default="Professional & Engaging")
    parser.add_argument("--words", type=int, default=900)
    parser.add_argument("--max-revisions", type=int, default=2)
    parser.add_argument("--hitl", action="store_true", help="Enable Human-in-the-Loop checkpoints")
    parser.add_argument("--no-search", action="store_true", help="Disable live search/Wikipedia")
    args = parser.parse_args()

    topic = args.title or input("Enter Blog Topic/Title: ").strip()
    run_cli(
        title=topic,
        audience=args.audience,
        tone=args.tone,
        word_count=args.words,
        max_revisions=args.max_revisions,
        hitl=args.hitl,
        web_search=not args.no_search,
    )
