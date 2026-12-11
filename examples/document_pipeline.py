"""A deterministic workflow (no LLM at all) showing the graph primitives on a
custom, typed state: conditional routing, a bounded retry loop and streaming.

    uv run python examples/document_pipeline.py
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agentic_workflow_engine import END, Graph, StepLimitExceeded


@dataclass
class Document:
    text: str
    language: str = "unknown"
    attempts: int = 0
    summary: str = ""
    route: str = ""
    log: list[str] = field(default_factory=list)


def detect_language(doc: Document) -> None:
    doc.attempts += 1
    lowered = f" {doc.text.lower()} "
    if any(w in lowered for w in (" le ", " la ", " les ", " est ")):
        doc.language = "fr"
    elif any(w in lowered for w in (" the ", " is ", " and ")):
        doc.language = "en"
    doc.log.append(f"detect#{doc.attempts} -> {doc.language}")


def normalize(doc: Document) -> None:
    """Fallback before retrying detection: strip punctuation and pad with spaces."""
    doc.text = "".join(c if c.isalnum() else " " for c in doc.text)
    doc.log.append("normalize")


def summarize(doc: Document) -> Document:
    words = doc.text.split()
    return Document(
        text=doc.text,
        language=doc.language,
        attempts=doc.attempts,
        summary=" ".join(words[:8]) + ("..." if len(words) > 8 else ""),
        log=[*doc.log, "summarize"],
    )


def route(doc: Document) -> str:
    if doc.language != "unknown":
        return "known"
    return "retry" if doc.attempts < 2 else "give_up"


def build_pipeline():
    graph: Graph[Document] = Graph("document-pipeline")
    graph.add_node("detect", detect_language)
    graph.add_node("normalize", normalize)
    graph.add_node("summarize", summarize)
    graph.add_node("manual_queue", lambda d: setattr(d, "route", "manual"))
    graph.add_node("publish", lambda d: setattr(d, "route", f"publish:{d.language}"))
    graph.set_entry_point("detect")
    graph.add_conditional_edges(
        "detect",
        route,
        {"known": "summarize", "retry": "normalize", "give_up": "manual_queue"},
    )
    graph.add_edge("normalize", "detect")
    graph.add_edge("summarize", "publish")
    graph.add_edge("publish", END)
    graph.add_edge("manual_queue", END)
    return graph.compile(max_steps=10)


def main() -> list[Document]:
    pipeline = build_pipeline()
    print(pipeline.to_mermaid(), end="\n\n")

    results = []
    for text in (
        "The engine is typed and the graph is validated before it runs.",
        "Le moteur est typé et les graphes sont validés.",
        "Status:the,build;is?green",
        "Lorem-ipsum,dolor;sit?amet",
    ):
        doc = Document(text=text)
        for event in pipeline.stream(doc):
            doc = event.state
        print(f"{doc.route:<14} {doc.summary or '-':<60} {doc.log}")
        results.append(doc)

    try:
        pipeline.run(Document(text="x"), max_steps=2)
    except StepLimitExceeded as exc:
        print(f"\nguard demo: {exc}")
    return results


if __name__ == "__main__":
    main()
