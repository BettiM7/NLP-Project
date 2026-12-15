"""Apply a bounded second opinion to an initial decision."""

import time


def apply_fallback(question, decision, fallback_strategy, *, deadline, route):
    details = decision["strategy_details"]
    details.update(fallback_status="not_needed", fallback_option_id=None,
                   answer_changed=False)
    if not route:
        return decision
    remaining = deadline - time.monotonic() - 0.25
    if remaining <= 0:
        details["fallback_status"] = "budget"
        return decision
    try:
        if hasattr(fallback_strategy, "predict_with_baseline"):
            fallback = fallback_strategy.predict_with_baseline(question, decision["option_id"], timeout=remaining)
        else:
            fallback = fallback_strategy.predict(question, timeout=remaining)
        details["fallback_raw_response"] = fallback.get("raw_response")
        if "strategy_details" in fallback:
            details["tools"] = fallback["strategy_details"]
        choice = fallback["option_id"]
        if choice is None:
            details.update(fallback_status="inconclusive",
                           fallback_failure_reason="Fallback returned no supported option")
            return decision
        if type(choice) is not int or choice not in {o["id"] for o in question["options"]}:
            raise ValueError("Fallback returned an invalid option")
    except TimeoutError as exc:
        details["fallback_status"] = "timeout"
        if hasattr(exc, "tool_details"):
            details["tools"] = exc.tool_details
        return decision
    except (RuntimeError, ValueError, KeyError, TypeError) as exc:
        details["fallback_status"] = "failed"
        details["fallback_failure_reason"] = str(exc)
        if hasattr(exc, "tool_details"):
            details["tools"] = exc.tool_details
        return decision
    details.update(fallback_status="used", fallback_option_id=choice,
                   answer_changed=decision["option_id"] is not None and choice != decision["option_id"],
                   fallback_raw_response=fallback.get("raw_response"))
    if "strategy_details" in fallback:
        details["tools"] = fallback["strategy_details"]
    return {**decision, "option_id": choice}
