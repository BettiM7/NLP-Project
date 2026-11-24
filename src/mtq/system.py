"""The answering system: router + experts behind one interface, shared by live play and offline eval."""

from __future__ import annotations

from mtq.llm import OllamaLetterSolver
from mtq.math_expert import MathExpert
from mtq.math_specialist import MathSpecialist
from mtq.rag_expert import RagExpert
from mtq.router import route


class System:
    """`mode="router"`: route each question to an expert; `mode="letter"`: baseline for everything."""

    def __init__(self, model: str = "qwen3:8b", base_url: str = "http://localhost:11434", mode: str = "router",
                 math_think: bool = False, use_rag: bool = True, rag_reader: str | None = None,
                 math_model: str | None = None):
        """math_model: a maths specialist (e.g. OpenMath-Nemotron) replaces the tool-calling math expert."""
        from mtq import wiki
        if use_rag and not wiki.CONTACT:  # ~8 req/min: retrieval would eat the whole 30 s deadline
            print("WARNING: MTQ_WIKI_CONTACT not set in .env -> Wikipedia allows ~10 req/min; RAG disabled "
                  "(Wikipedia categories use the letter baseline).")
            use_rag = False
        self.mode, self.use_rag = mode, use_rag
        self.experts = {"letter": OllamaLetterSolver(model, base_url=base_url),
                        "math": (MathSpecialist(math_model, scorer_model=model, base_url=base_url) if math_model
                                 else MathExpert(model, base_url=base_url, think=math_think)),
                        "rag": RagExpert(model, base_url=base_url, reader_model=rag_reader)}

    def choose(self, question: dict) -> tuple[str, str]:
        if self.mode == "letter":
            return "letter", "forced"
        expert, why = route(question)
        if expert == "rag" and not self.use_rag:
            return "letter", why + "|rag_off"
        return expert, why

    def warm_up(self) -> float:
        """Load every model the experts will call, so no question pays a model-load cost."""
        t = self.experts["letter"].warm_up()
        rag = self.experts["rag"]
        if self.use_rag and rag.reader_model != rag.model:
            t += rag.scorer.warm_up()
        math = self.experts["math"]
        if getattr(math, "model", None) and math.model != self.experts["letter"].model:
            import requests
            requests.post(f"{math.base_url}/api/chat", json={"model": math.model, "stream": False, "keep_alive": "2h",
                          "messages": [{"role": "user", "content": "1+1?"}],
                          "options": {"num_predict": 5, "num_ctx": math.num_ctx}}, timeout=300)
        return t

    def config(self) -> dict:
        math = self.experts["math"]
        rag = self.experts["rag"]
        return {"system": self.mode, "use_rag": self.use_rag, "model": self.experts["letter"].model,
                "experts": {"letter": {"system_prompt": self.experts["letter"].system},
                            "math": {"name": math.name, "model": math.model, "think": getattr(math, "think", None),
                                     "system_prompt": math.system, "max_steps": getattr(math, "max_steps", None),
                                     "max_tokens": math.max_tokens,
                                     "tool": "run_python" if isinstance(math, MathExpert) else None},
                            "rag": {"name": rag.name, "reader_model": rag.reader_model, "system_prompt": rag.system, "k": rag.k, "full_pages": rag.full_pages,
                                    "source": "wikipedia_api"} if self.use_rag else None}}
