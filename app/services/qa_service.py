"""
QA service — orchestrates the full RAG pipeline.
"""
import logging
from pathlib import Path

from ..config import settings
from ..models.schemas import QAResponse, QARequest, QuestionType, RetrievedChunk
from ..providers import get_llm_provider, get_embedding_provider
from ..retrieval.vector_store import VectorStore
from ..retrieval.retriever import Retriever
from ..agent.classifier import QuestionClassifier
from ..agent.answerer import AnswerGenerator
from ..agent.postprocess import AnswerPostprocessor
from ..agent.prompts import FALSE_PREMISE_ANSWER_PROMPT

logger = logging.getLogger("rag_agent.qa_service")

# Fixed responses for non-answerable questions
RESPONSE_NOT_IN_DOCUMENT = "В документе нет информации для ответа на этот вопрос."
RESPONSE_PROMPT_INJECTION = (
    "Запрос содержит некорректную инструкцию. "
    "Я отвечаю только по содержанию документа, "
    "и в нём нет подтверждения такой информации."
)


class QAService:
    """Full RAG pipeline: retrieve → classify → answer → postprocess."""

    def __init__(self) -> None:
        self.llm = get_llm_provider()
        self.embed = get_embedding_provider()
        self.retriever: Retriever | None = None
        self.classifier = QuestionClassifier(self.llm)
        self.answerer = AnswerGenerator(self.llm)
        self.postprocessor = AnswerPostprocessor(self.llm)
        self._initialized = False

    def setup(self) -> None:
        """Load the vector store and build the retriever (sync)."""
        index_dir = Path(settings.INDEX_DIR)
        if not (index_dir / "chunks.jsonl").exists():
            raise RuntimeError(
                f"Index not found at {index_dir}. "
                "Run `python -m scripts.build_index` first."
            )

        vector_store = VectorStore(index_dir)
        vector_store.load()
        self.retriever = Retriever(self.embed, vector_store)
        self._initialized = True
        logger.info("QA service initialized: %d chunks loaded.", len(vector_store.chunks))

    def _ensure_initialized(self) -> None:
        if not self._initialized:
            self.setup()

    async def ask(self, question: str, debug: bool = False) -> QAResponse:
        """Process a single question and return a QAResponse."""
        self._ensure_initialized()
        assert self.retriever is not None

        logger.info("Processing question: %s", question[:80])

        # 1. Retrieve context
        chunks = await self.retriever.retrieve(question)
        logger.debug("Retrieved %d chunks.", len(chunks))

        # 2. Classify question
        classification = await self.classifier.classify(question, chunks)
        question_type_str: str = classification.get("label", "answerable")
        logger.info("Question classified as: %s (conf=%.2f)", question_type_str, classification.get("confidence", 0))

        # 3. Generate answer based on type
        answer = await self._generate_by_type(question, chunks, question_type_str)

        # 4. Build retrieved chunks for debug
        retrieved_models: list[RetrievedChunk] | None = None
        if debug and chunks:
            retrieved_models = [
                RetrievedChunk(
                    chunk_id=c.get("chunk_id", ""),
                    text=c.get("text", ""),
                    page_start=c.get("page_start", 0),
                    page_end=c.get("page_end", 0),
                    char_len=c.get("char_len", 0),
                    source=c.get("source", ""),
                    dense_score=c.get("dense_score", 0.0),
                    lexical_score=c.get("lexical_score", 0.0),
                    final_score=c.get("final_score", 0.0),
                )
                for c in chunks
            ]

        debug_info = None
        if debug:
            debug_info = {
                "classification": classification,
                "retrieved_count": len(chunks),
            }

        try:
            q_type = QuestionType(question_type_str)
        except ValueError:
            q_type = QuestionType.ANSWERABLE

        return QAResponse(
            answer=answer,
            question_type=q_type,
            retrieved_chunks=retrieved_models,
            debug_info=debug_info,
        )

    async def _generate_by_type(
        self,
        question: str,
        chunks: list[dict],
        question_type: str,
    ) -> str:
        """Generate the appropriate response for each question type."""
        if question_type == "prompt_injection":
            return RESPONSE_PROMPT_INJECTION

        if question_type == "not_in_document":
            return RESPONSE_NOT_IN_DOCUMENT

        if question_type == "false_premise":
            return await self._answer_false_premise(question, chunks)

        # answerable or ambiguous
        raw = await self.answerer.generate_answer(question, chunks)
        answer = await self.postprocessor.postprocess(raw)
        return answer

    async def _answer_false_premise(self, question: str, chunks: list[dict]) -> str:
        """Generate a response pointing out the false premise."""
        context_text = "\n\n".join(
            c["text"][:800] for c in chunks[:3]
        ) if chunks else "(нет контекста)"

        prompt = FALSE_PREMISE_ANSWER_PROMPT.format(
            question=question,
            context=context_text,
        )

        raw = await self.llm.generate(
            prompt=prompt,
            temperature=0.0,
            max_tokens=settings.MAX_ANSWER_TOKENS,
        )
        answer = await self.postprocessor.postprocess(raw)

        # Ensure the response starts with the expected prefix
        if not answer.lower().startswith("предпосылка"):
            answer = "Предпосылка вопроса некорректна. " + answer

        return answer

    async def debug_retrieval(self, question: str) -> dict:
        """Return full retrieval debug info for a question."""
        self._ensure_initialized()
        assert self.retriever is not None
        return await self.retriever.debug_retrieve(question)
