from typing import List, Optional
from pydantic import BaseModel, Field


class CritiqueResult(BaseModel):
    """Structured quality evaluation produced by the Critic Agent."""

    score: int = Field(
        default=7,
        ge=1,
        le=10,
        description="Overall draft quality score from 1 (poor) to 10 (publication-ready).",
    )
    approved: bool = Field(
        default=False,
        description="True if the draft meets publication standards (typically score >= 8).",
    )
    strengths: List[str] = Field(
        default_factory=list,
        description="Key strengths observed in the current draft.",
    )
    improvements: List[str] = Field(
        default_factory=list,
        description="Specific, actionable improvements needed before publishing.",
    )
    feedback_summary: str = Field(
        default="",
        description="Concise revision instructions for the Writer Agent.",
    )


class SEOMetadata(BaseModel):
    """Structured SEO and social promotion metadata produced by the Publisher Agent."""

    seo_title: str = Field(default="", description="SEO-optimized meta title (50-60 chars).")
    meta_description: str = Field(
        default="", description="Compelling meta description (140-160 chars)."
    )
    slug: str = Field(default="", description="URL-friendly kebab-case slug.")
    keywords: List[str] = Field(
        default_factory=list, description="5-8 relevant SEO keywords/tags."
    )
    linkedin_post: str = Field(
        default="",
        description="Ready-to-share LinkedIn post summarizing the blog with relevant hashtags.",
    )


class BlogState(BaseModel):
    """Shared state passed across all nodes in the LangGraph blog generation workflow."""

    # User Inputs
    title: str = Field(default="", description="Blog topic or working title.")
    audience: str = Field(default="General tech readers", description="Target audience.")
    tone: str = Field(default="Professional & Engaging", description="Desired writing tone.")
    target_word_count: int = Field(default=900, description="Approximate target word count.")
    use_web_search: bool = Field(
        default=True, description="Whether to enrich research with live search/Wikipedia."
    )

    # Researcher Output
    research: str = Field(default="", description="Structured research outline and key facts.")
    research_sources: List[str] = Field(
        default_factory=list, description="Sources or snippets gathered during research."
    )
    research_feedback: str = Field(
        default="", description="Human feedback to refine the research outline."
    )

    # Writer & Critic Output
    draft: str = Field(default="", description="Current blog draft in Markdown.")
    draft_feedback: str = Field(
        default="", description="Feedback from Critic or Human for revising the draft."
    )
    quality_score: int = Field(default=0, description="Latest Critic quality score (1-10).")
    critique: Optional[CritiqueResult] = Field(
        default=None, description="Structured critique details from the Critic Agent."
    )

    # Editor & Publisher Output
    final_blog: str = Field(default="", description="Polished, publication-ready blog post.")
    seo_metadata: Optional[SEOMetadata] = Field(
        default=None, description="Generated SEO metadata and LinkedIn promo post."
    )

    # Workflow Metadata
    revision_count: int = Field(default=0, description="Number of writer revisions completed.")
    max_revisions: int = Field(default=2, description="Maximum allowed auto-revisions.")
    logs: List[str] = Field(
        default_factory=list, description="Step-by-step execution trace for observability."
    )
