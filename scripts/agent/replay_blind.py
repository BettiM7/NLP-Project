"""Replay the matcher + decision steps of a blind run with other models / prompts.

The blind answers and MC answers are taken from the logged run (fixed), so only the matcher and the
reveal step vary. For each variant we re-run, on every blind-answerable question:
  match(blind answer) -> agree with MC? -> else reveal (main model, options + blind answer) -> final
and score on known answers / eval sets.

    python scripts/agent/replay_blind.py BLIND_RUN_ID --matchers qwen3:4b:v1 qwen3:4b:v2 qwen3.5:9b:v2 --reveal v1 v2

Prompts: matcher v1 (original), v2 (strict: NONE when vague / not stated / several fit);
         reveal v1 (original), v2 (independent answer framed as an expert's; choose its option if one states it).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mtq import blind_expert as be  # noqa: E402
from mtq.labels import build_labels  # noqa: E402
from mtq.llm import LETTERS, format_question  # noqa: E402
from mtq.metrics import load_events  # noqa: E402

MATCH_V2 = ("You check whether a candidate answer to a quiz question is the same as one of the options.\n"
            "Choose an option ONLY if it states the same thing as the candidate (same entity, value or meaning; "
            "paraphrases and different formatting are fine).\n"
            "Answer NONE if: the candidate is vaguer than the options, the candidate names something that no option "
            "states, or the candidate could fit more than one option. Do NOT use your own knowledge to pick the "
            "correct option: only compare.\n\n"
            "Question: {question}\nCandidate answer: {candidate}\n\nOptions:\n{options}")
REVEAL_V2 = ("An expert answered this question WITHOUT seeing the options: \"{blind}\".\n"
             "If one option states the expert's answer, choose that option unless you are certain the expert is wrong. "
             "If no option states it, choose the option you believe is correct.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--main", default="qwen3.5:9b")
    p.add_argument("--matchers", nargs="+", default=["qwen3:4b:v1", "qwen3:4b:v2"])
    p.add_argument("--reveal", nargs="+", default=["v1", "v2"])
    p.add_argument("--eval", default=str(ROOT / "data" / "eval" / "all.jsonl"))
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    labels = build_labels()
    sets = {json.loads(l)["qkey"]: json.loads(l)["eval_set"] for l in Path(a.eval).read_text(encoding="utf-8").splitlines() if l.strip()}
    items = []
    for ev in load_events([a.run]):
        g = (ev.get("solver_info") or {}).get("blind") or {}
        if g.get("blindable") != "ok":
            continue
        blind = g.get("blind_answer_2") or g.get("blind_answer") or ""
        q = {"text": ev["text"], "category": ev["category"], "options": ev["options"]}
        items.append((ev, q, blind, g))
    print(f"{len(items)} blind-answerable questions from {a.run}\n")
    header = f"{'matcher':<22}{'reveal':<7}{'match ok/wrong/NONE (known)':>28}{'final right/wrong (known)':>26}{'probe_wrong elim':>17}{'changed vs MC':>14}"
    print(header + "\n" + "-" * len(header))
    for spec in a.matchers:
        model, ver = spec.rsplit(":", 1)
        for rv in a.reveal:
            x = be.BlindExpert(a.main, matcher_model=model)
            if ver == "v2":
                be.MATCH_PROMPT = MATCH_V2
            else:
                be.MATCH_PROMPT = ORIGINAL_MATCH
            c = Counter()
            for ev, q, blind, g in items:
                lab = labels.get(ev["qkey"])
                gold = lab.answer() if lab else None
                texts = {o["id"]: o["text"] for o in q["options"]}
                oid, method, conf, _ = x.match(q, blind, 20)
                mtext = texts.get(oid)
                if gold:
                    c["m_ok" if (mtext and lab.judge(mtext)) else ("m_none" if oid is None else "m_wrong")] += 1
                if oid is not None and oid == g.get("mc_option"):
                    final = g.get("mc_text")
                else:
                    body = x.mc.request_body(q)
                    tmpl = REVEAL_V2 if rv == "v2" else be.REVEAL_PROMPT
                    body["messages"][-1]["content"] = tmpl.format(blind=blind or "(no answer)") + "\n\n" + format_question(q)
                    out, _ = x._post(body, 30)
                    final = texts.get(x.mc.parse(q, out).option_id)
                j = lab.judge(final) if (lab and final) else None
                if gold:
                    c["f_ok" if j else "f_wrong"] += 1
                if sets.get(ev["qkey"]) == "probe_wrong" and j is False:
                    c["pw"] += 1
                c["changed"] += final != g.get("mc_text")
            print(f"{spec:<22}{rv:<7}{str(c['m_ok']) + '/' + str(c['m_wrong']) + '/' + str(c['m_none']):>28}"
                  f"{str(c['f_ok']) + '/' + str(c['f_wrong']):>26}{c['pw']:>17}{c['changed']:>14}", flush=True)
    # reference: plain MC on the same questions
    c = Counter()
    for ev, q, blind, g in items:
        lab = labels.get(ev["qkey"])
        if lab and lab.answer():
            c["ok" if lab.judge(g.get("mc_text")) else "wrong"] += 1
        if sets.get(ev["qkey"]) == "probe_wrong" and lab and lab.judge(g.get("mc_text")) is False:
            c["pw"] += 1
    print(f"{'(MC only, reference)':<29}{'':>28}{str(c['ok']) + '/' + str(c['wrong']):>26}{c['pw']:>17}{0:>14}")


ORIGINAL_MATCH = be.MATCH_PROMPT

if __name__ == "__main__":
    main()
