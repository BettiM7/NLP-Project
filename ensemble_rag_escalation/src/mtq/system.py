"""The answering system: router + experts behind one interface, shared by live play and offline eval."""

from __future__ import annotations

from mtq.llm import SYSTEM_PROMPTS, OllamaLetterSolver
from mtq.math_expert import MathExpert
from mtq.math_specialist import MathSpecialist
from mtq.rag_expert import RagExpert
from mtq.structured import StructuredSolver
from mtq.ensemble import EnsembleSolver, parse_members
from mtq.blind_expert import BlindExpert
from mtq.escalation import EscalatingSolver
from mtq.router import route


class System:
    """`mode="router"`: route each question to an expert; `mode="letter"`: baseline for everything."""

    def __init__(self, model: str = "qwen3:8b", base_url: str = "http://localhost:11434", mode: str = "router",
                 math_think: bool = False, use_rag: bool = True, rag_reader: str | None = None,
                 math_model: str | None = None, letter_mode: str = "logprob", matcher_model: str = "qwen3:4b",
                 letter_prompt: str = "v1", ensemble: str | None = None, escalate: bool = False,
                 rag_weight: float = 0.5):
        """letter_mode: "logprob" (one model), "structured" (JSON with confidence) or "ensemble"
        (several models in parallel, averaged probabilities; members like "qwen3.5:9b:v2,gemma4:12b:v3")."""
        """math_model: a maths specialist (e.g. OpenMath-Nemotron) replaces the tool-calling math expert."""
        """escalate: Wikipedia-category questions get the letter answer first; RAG runs only when it is disputed
        (ensemble not unanimous) and the two probability vectors are blended with rag_weight (mtq.escalation)."""
        from mtq import wiki
        if use_rag and not wiki.CONTACT:  # ~8 req/min: retrieval would eat the whole 30 s deadline
            print("WARNING: MTQ_WIKI_CONTACT not set in .env -> Wikipedia allows ~10 req/min; RAG disabled "
                  "(Wikipedia categories use the letter baseline).")
            use_rag = False
        self.mode, self.use_rag = mode, use_rag
        self.escalate = escalate and use_rag
        self.letter_mode, self.letter_prompt = letter_mode, letter_prompt
        if letter_mode == "ensemble":
            letter = EnsembleSolver(parse_members(ensemble), base_url=base_url)
        elif letter_mode == "structured":
            letter = StructuredSolver(model, base_url=base_url)
        else:
            letter = OllamaLetterSolver(model, base_url=base_url, system=SYSTEM_PROMPTS[letter_prompt])
        self.experts = {"letter": letter,
                        "math": (MathSpecialist(math_model, scorer_model=model, base_url=base_url) if math_model
                                 else MathExpert(model, base_url=base_url, think=math_think)),
                        "rag": RagExpert(model, base_url=base_url, reader_model=rag_reader),
                        "blind": BlindExpert(model, matcher_model=matcher_model, base_url=base_url)}
        self.experts["escalate"] = EscalatingSolver(letter, self.experts["rag"], rag_weight=rag_weight)

    def choose(self, question: dict) -> tuple[str, str]:
        if self.mode == "letter":
            return "letter", "forced"
        if self.mode == "blind":
            return "blind", "forced"
        expert, why = route(question)
        if expert == "rag" and not self.use_rag:
            return "letter", why + "|rag_off"
        if expert == "rag" and self.escalate:
            return "escalate", why + "|escalate"
        return expert, why

    def warm_up(self) -> float:
        """Load every model the experts will call, so no question pays a model-load cost."""
        t = (self.experts["letter"].fallback if self.letter_mode == "structured" else self.experts["letter"]).warm_up()
        if self.letter_mode == "ensemble" and self.mode == "router":  # the math expert's model too
            OllamaLetterSolver(self.experts["math"].model, base_url=self.experts["math"].base_url).warm_up()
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
        return {"system": self.mode, "letter_mode": self.letter_mode,
                "letter_name": getattr(self.experts["letter"], "name", None), "letter_prompt": getattr(self, "letter_prompt", "v1"), "use_rag": self.use_rag,
                "escalate": {"rag_weight": self.experts["escalate"].rag_weight, "trigger": "ensemble not unanimous / confidence < "
                             f"{self.experts['escalate'].conf_trigger}"} if self.escalate else None, "model": self.experts["letter"].model,
                "experts": {"letter": {"system_prompt": self.experts["letter"].system},
                            "math": {"name": math.name, "model": math.model, "think": getattr(math, "think", None),
                                     "system_prompt": math.system, "max_steps": getattr(math, "max_steps", None),
                                     "max_tokens": math.max_tokens,
                                     "tool": "run_python" if isinstance(math, MathExpert) else None},
                            "rag": {"name": rag.name, "reader_model": rag.reader_model, "system_prompt": rag.system, "k": rag.k, "full_pages": rag.full_pages,
                                    "source": "wikipedia_api"} if self.use_rag else None}}
