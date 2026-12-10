"""Grounded LLM synthesizer with Pydantic structured outputs and citation verification."""

from collections.abc import Sequence
from typing import Any, Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from finrag.config import Settings, load_settings
from finrag.llm import get_chat_model
from finrag.models import MetricAnswer, PassageMatch


class GroundedResponse(BaseModel):
    """Structured answer schema enforced on the LLM."""

    answer: str = Field(
        description=(
            "Concise financial analyst answer using ONLY the provided evidemce. "
            "Cite passages inline as [passage_id]. If evidence is insufficient, "
            "explicitly state that the provided filings do no contain enough information "
            "to answer the question and abstain from answering."
        )
    )

    cited_passage_ids: list[str] = Field(
        default_factory=list,
        description="Exact passage_id values from the provided context that supports the answer.",
    )

    abstained: bool = Field(
        default=False,
        description="True if the provided evidence is insufficient to answer the question.",
    )

    confidence: Literal["high", "medium", "low"] = Field(
        default="medium",
        description="Confidence level of the answer based on the strength of retrieved evidence.",
    )

    invalid_citation: list[str] = Field(
        default_factory=list,
        description="Populated programmatically if the LLM cites an ID not in the context.",
    )


SYSTEM_PROMPT = """
You are an expert financial filing analyst.

Rules you MUST follow:
1. Answer using ONLY the provided DETERMINISTIC CALCULATIONS and RETRIEVED PASSAGES.
2. NEVER perform your own financial arithmetic. Quote deterministic calculation values and formulas verbatim.
3. Cite every qualitative claim inline using the exact bracketed passage ID, e.g. [hsbc-2024-p4-c6].
4. Only list passage IDs in `cited_passage_ids` that appear verbatim in the RETRIEVED PASSAGES.
5. If the evidence does not answer the question (for example, only Table of Contents or unrelated text was retrieved), set `abstained=true`, `confidence="low"`, and clearly state what is missing.
6. Include any accounting-standard warnings (e.g., IFRS vs. US-GAAP) when present.
"""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "user",
            "Question:\n{question}\n\n"
            "DETERMINISTIC CALCULATIONS:\n{metrics_context}\n\n"
            "RETRIEVED PASSAGES:\n{passages_context}",
        ),
    ]
)


def format_evidence_context(
    passages: Sequence[PassageMatch],
    metrics: Sequence[MetricAnswer] = (),
) -> tuple[str, str]:
    """Format deterministic metrics and retrieved passages into labeled LLM context."""
    if metrics:
        metric_lines = []
        for m in metrics:
            inputs_str = "; ".join(
                f"{inp.label}={inp.value} {inp.unit} ({inp.citation.source_id}, p.{inp.citation.page})"
                for inp in m.inputs
            )
            warn_str = f" | WARNINGS: {'; '.join(m.warnings)}" if m.warnings else ""
            metric_lines.append(
                f"- {m.metric} ({m.year}): {m.value} {m.unit} | formula: {m.formula} | "
                f"inputs: {inputs_str}{warn_str}"
            )
        metrics_context = "\n".join(metric_lines)
    else:
        metrics_context = "None provided."

    if passages:
        passage_lines = [
            f"[{p.passage_id}] ({p.citation.ticker or p.citation.issuer} {p.citation.year} | "
            f"{p.citation.locator}, p.{p.citation.page}, score={p.score:.3f})\n{p.text}"
            for p in passages
        ]
        passages_context = "\n\n".join(passage_lines)
    else:
        passages_context = "None retrieved."

    return metrics_context, passages_context


def verify_citations(
    response: GroundedResponse,
    passages: Sequence[PassageMatch],
) -> GroundedResponse:
    """Validate that every cited passage ID actually exists in the retrieved context."""
    valid_ids = {p.passage_id for p in passages}
    valid_cited = [pid for pid in response.cited_passage_ids if pid in valid_ids]
    invalid_cited = [pid for pid in response.cited_passage_ids if pid not in valid_ids]

    return response.model_copy(
        update={
            "cited_passage_ids": valid_cited,
            "invalid_citations": invalid_cited,
        }
    )


def synthesize_answer(
    question: str,
    passages: Sequence[PassageMatch],
    *,
    metrics: Sequence[MetricAnswer] = (),
    settings: Settings | None = None,
    llm: Any | None = None,
) -> GroundedResponse:
    """Generate a grounded, citation-verified answer from retrieved passages & metrics."""
    if not question or not question.strip():
        raise ValueError("Question must not be empty")
    # Short-circuit: never call the LLM when there is zero evidence
    if not passages and not metrics:
        return GroundedResponse(
            answer="I do not have enough evidence in the provided filings to answer this question.",
            cited_passage_ids=[],
            abstained=True,
            confidence="low",
            invalid_citations=[],
        )
    metrics_context, passages_context = format_evidence_context(passages, metrics)
    chat_model = llm or get_chat_model(settings or load_settings(), temperature=0.0)
    structured_llm = chat_model.with_structured_output(GroundedResponse)
    chain = PROMPT | structured_llm
    raw_response: GroundedResponse = chain.invoke(
        {
            "question": question,
            "metrics_context": metrics_context,
            "passages_context": passages_context,
        }
    )
    return verify_citations(raw_response, passages)
