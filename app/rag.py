from dotenv import load_dotenv
from google import genai

from app.retriever import Retriever

load_dotenv()

MODEL_NAME = "gemini-3.1-flash-lite"

SYSTEM_INSTRUCTION = """You are a technical assistant answering questions strictly from the provided PyTorch documentation excerpts.
Rules:
1. Answer using only the facts inside the provided context excerpts.
2. Cite the exact chunk_id in square brackets after each key claim, e.g. [amp_examples.md::0].
3. If the context does not contain enough information to answer, state clearly that the provided docs do not cover it.
4. Keep answers concise, accurate, and include short code snippets only if they appear in the context.
"""


def format_context(hits: list[dict]) -> str:
    blocks = []
    for hit in hits:
        blocks.append(
            f"[{hit['chunk_id']}] (source: {hit['source']}, score: {hit['score']:.4f})\n"
            f"{hit['text']}"
        )
    return "\n\n---\n\n".join(blocks)


class RAGPipeline:
    def __init__(
        self,
        retriever: Retriever | None = None,
        model_name: str = MODEL_NAME,
    ) -> None:
        self.retriever = retriever or Retriever()
        
        self.client = genai.Client()
        self.model_name = model_name

    def ask(self, question: str, top_k: int = 4) -> dict:
        hits = self.retriever.search(question, top_k=top_k)
        context = format_context(hits)

        prompt = (
            f"Context excerpts:\n\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer with inline [chunk_id] citations:"
        )

        
        interaction = self.client.interactions.create(
            model=self.model_name,
            system_instruction = SYSTEM_INSTRUCTION,
            input = prompt,
            store = False,
            timeout = 60.0,
            generation_config = {
                "thinking_level": "minimal",
                "max_output_tokens": 1500,
            },
        )
        return {
            "question": question,
            "answer": interaction.output_text,
            "sources": [
                {
                    "chunk_id": hit["chunk_id"],
                    "source": hit["source"],
                    "score": hit["score"],
                }
                for hit in hits
            ],
        }


if __name__ == "__main__":
    rag = RAGPipeline()
    questions = [
        "How does GradScaler prevent float16 gradient underflow?",
        "How do I make PyTorch results reproducible?",
        "How does the CUDA caching allocator manage GPU memory?",
    ]

    for q in questions:
        print(f"\n{'=' * 70}\nQ: {q}\n")
        result = rag.ask(q, top_k=4)
        print(result["answer"])
        print("\nRetrieved:", [s["chunk_id"] for s in result["sources"]])