import uuid
import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command

try:
    from .graph import build_graph
    from .state import BlogState
except ImportError:
    from graph import build_graph
    from state import BlogState

load_dotenv()

st.set_page_config(
    page_title="Multi-Agent Blog Generator",
    page_icon="✍️",
    layout="wide",
)

st.title("✍️ Multi-Agent Blog Generator (LangGraph)")
st.caption(
    "Researcher → Writer → Critic (Self-Correction Loop) → Human-in-the-Loop → Editor → SEO Publisher"
)

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Workflow Settings")
    tone = st.selectbox(
        "Writing Tone",
        [
            "Professional & Engaging",
            "Technical Deep-Dive",
            "Conversational & Storytelling",
            "Executive Summary",
        ],
    )
    target_word_count = st.slider("Target Word Count", 400, 2000, 900, step=100)
    max_revisions = st.slider("Max Auto-Revisions (Critic Loop)", 0, 3, 2)
    use_web_search = st.toggle("Enable Live Context (Serper / Wikipedia)", value=True)
    human_in_the_loop = st.toggle("Enable Human-in-the-Loop Checkpoints", value=False)

    if st.button("🔄 Reset Session", use_container_width=True):
        for key in ["thread_id", "graph", "result"]:
            st.session_state.pop(key, None)
        st.rerun()

# Input form
col1, col2 = st.columns([2, 1])
with col1:
    title = st.text_input(
        "Blog Topic / Title",
        placeholder="e.g., How Multi-Agent Systems with LangGraph Are Transforming AI Workflows",
    )
with col2:
    audience = st.text_input(
        "Target Audience",
        value="Software Engineers & AI Developers",
    )

if st.button("🚀 Generate Blog", type="primary", disabled=not title.strip()):
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.graph = build_graph(human_in_the_loop=human_in_the_loop)
    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    initial_state = BlogState(
        title=title.strip(),
        audience=audience.strip() or "General Tech Readers",
        tone=tone,
        target_word_count=target_word_count,
        max_revisions=max_revisions,
        use_web_search=use_web_search,
    )

    with st.spinner("Running multi-agent workflow..."):
        st.session_state.result = st.session_state.graph.invoke(initial_state, config=config)

result = st.session_state.get("result")

# Handle Human-in-the-Loop Interrupts
if result and "__interrupt__" in result:
    interrupt_payload = result["__interrupt__"][0].value
    stage = interrupt_payload.get("stage", "review")

    st.warning(f"⏸️ Workflow Paused for Human Review: **{stage.replace('_', ' ').title()}**")

    if "research" in interrupt_payload:
        with st.expander("📚 Review Research Brief", expanded=True):
            st.markdown(interrupt_payload["research"])
    elif "draft" in interrupt_payload:
        st.info(f"Critic Quality Score: **{interrupt_payload.get('quality_score', 'N/A')}/10**")
        with st.expander("📝 Review Blog Draft", expanded=True):
            st.markdown(interrupt_payload["draft"])

    feedback_input = st.text_area(
        "Provide revision feedback (leave blank or click Approve to continue):",
        key=f"hitl_{stage}",
    )

    c_approve, c_revise = st.columns(2)
    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    with c_approve:
        if st.button("✅ Approve & Continue", type="primary", use_container_width=True):
            with st.spinner("Resuming workflow..."):
                st.session_state.result = st.session_state.graph.invoke(
                    Command(resume="approve"), config=config
                )
            st.rerun()

    with c_revise:
        if st.button(
            "✏️ Request Revision",
            disabled=not feedback_input.strip(),
            use_container_width=True,
        ):
            with st.spinner("Applying your feedback..."):
                st.session_state.result = st.session_state.graph.invoke(
                    Command(resume=feedback_input.strip()), config=config
                )
            st.rerun()

# Render completed results
elif result:
    st.success(
        f"✅ Blog Generated! | Critic Score: **{result.get('quality_score', 'N/A')}/10** "
        f"| Revisions: **{result.get('revision_count', 0)}**"
    )

    tab_blog, tab_research, tab_critique, tab_seo, tab_logs = st.tabs([
        "📄 Final Blog",
        "🔎 Research Brief",
        "🧪 Critic Evaluation",
        "📈 SEO & LinkedIn Post",
        "📜 Execution Trace",
    ])

    with tab_blog:
        final_blog = result.get("final_blog", "")
        st.markdown(final_blog)
        st.download_button(
            "⬇️ Download Blog (.md)",
            data=final_blog,
            file_name="generated_blog.md",
            mime="text/markdown",
        )

    with tab_research:
        sources = result.get("research_sources", [])
        if sources:
            st.caption(f"Sources used: {', '.join(sources)}")
        st.markdown(result.get("research", ""))

    with tab_critique:
        critique = result.get("critique")
        if critique:
            st.metric("Quality Score", f"{critique.score} / 10")
            st.write("**Strengths:**")
            for item in critique.strengths:
                st.markdown(f"- {item}")
            if critique.improvements:
                st.write("**Improvements Noted:**")
                for item in critique.improvements:
                    st.markdown(f"- {item}")
            if critique.feedback_summary:
                st.info(f"Feedback Summary: {critique.feedback_summary}")

    with tab_seo:
        seo = result.get("seo_metadata")
        if seo:
            st.text_input("SEO Title", value=seo.seo_title)
            st.text_area("Meta Description", value=seo.meta_description, height=80)
            st.text_input("URL Slug", value=seo.slug)
            st.write("**Keywords:**", ", ".join(seo.keywords))
            st.subheader("💼 Ready-to-Share LinkedIn Post")
            st.text_area("LinkedIn Post", value=seo.linkedin_post, height=220)

    with tab_logs:
        for idx, log_line in enumerate(result.get("logs", []), start=1):
            st.markdown(f"{idx}. `{log_line}`")
