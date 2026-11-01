"""Executive functions as quantitative models, not adjectives.

Each of these is a named effect from the experimental literature with a known *signature* — a
qualitative prediction that must hold. That is what makes them testable without a model: the
selftest asserts the signature, so a kernel that "sounds right" but predicts the wrong direction
fails immediately.

  inhibition            stop-signal race (Logan & Cowan): a response is withheld only if the stop
                        process finishes first, so stopping depends on the delay.
  set_shifting          switch cost: repeating a task is cheaper than switching to it.
  updating              capacity-limited working memory with displacement, not decay.
  directed_forgetting   a "forget" cue reduces recall of the cued material, and costs more when
                        the cue is applied to a whole list than to single items.
  retrieval_inhibition  retrieving one competitor suppresses its rivals (Anderson & Bjork).
"""
from __future__ import annotations

from .base import SkillSpec


# --- 1. response inhibition: the stop-signal race -----------------------------------
def stop_signal(go_rt_ms: float, stop_delay_ms: float, stop_ssrt_ms: float = 200.0) -> dict:
    """Logan's race: respond unless the stop process completes before the go process.

    Stop-signal reaction time (SSRT) is roughly constant, so inhibition succeeds when
    `stop_delay + SSRT < go_rt` — which is why stopping gets harder the later the signal.
    """
    finish_stop = stop_delay_ms + stop_ssrt_ms
    inhibited = finish_stop < go_rt_ms
    return {"inhibited": inhibited, "margin_ms": round(go_rt_ms - finish_stop, 1),
            "note": "inhibited" if inhibited else "response escaped — signal came too late"}


# --- 2. set shifting: the switch cost -----------------------------------------------
def switch_cost(repeats: int, switches: int, base_ms: float = 450.0,
                cost_ms: float = 120.0) -> dict:
    repeat_rt = base_ms
    switch_rt = base_ms + cost_ms
    total = repeats * repeat_rt + switches * switch_rt
    return {"repeat_rt": repeat_rt, "switch_rt": switch_rt,
            "total_ms": round(total, 1),
            "mean_rt": round(total / max(1, repeats + switches), 1),
            "cost": round((switch_rt - repeat_rt) / repeat_rt * 100, 1)}


# --- 3. updating: capacity with displacement ----------------------------------------
def update(buffer, new_items, capacity: int = 4) -> dict:
    """Working memory does not decay, it DISPLACES: the newest items push the oldest out.

    That distinction matters operationally — a decay model would let an old item survive a
    quiet period, and this one will not.
    """
    buf = list(buffer)
    evicted = []
    for it in new_items:
        buf.append(it)
        while len(buf) > capacity:
            evicted.append(buf.pop(0))
    return {"buffer": buf, "evicted": evicted, "overloaded": bool(evicted)}


# --- 4. directed forgetting ---------------------------------------------------------
def directed_forgetting(items, cue: str = "forget", strength: float = 1.0) -> dict:
    """List-method vs item-method. A whole-list forget cue costs more than per-item cues,
    because the list cue also removes the organisational context the items were stored in."""
    items = list(items)
    if cue == "forget":
        retained = items[: max(0, int(len(items) * (1 - 0.55 * strength)))]
        lost = len(items) - len(retained)
        return {"retained": retained, "lost": lost,
                "context_lost": True,
                "note": "list cue: items go AND their retrieval context goes"}
    retained = [it for i, it in enumerate(items) if i % 2 == 0]
    return {"retained": retained, "lost": len(items) - len(retained),
            "context_lost": False, "note": "item cue: only the cued items go"}


# --- 5. retrieval-induced forgetting ------------------------------------------------
def retrieval_induced_forgetting(practiced_strength: float = 0.25,
                                 competitors: int = 3) -> dict:
    """Practising one item from a category strengthens it and SUPPRESSES its rivals, while
    items in unpractised categories are untouched. The suppression is the interesting part:
    it is the mechanism behind "I know it, I just can't get it"."""
    practiced = min(1.0, 0.6 + practiced_strength)
    suppression = min(0.45, 0.15 * competitors)
    rival = max(0.0, 0.6 - suppression)
    unrelated = 0.6
    return {"practiced": round(practiced, 3), "rival": round(rival, 3),
            "unrelated": round(unrelated, 3),
            "rif": round(unrelated - rival, 3)}


def _selftest():
    r = []
    r.append(("early stop signal inhibits", stop_signal(500, 50)["inhibited"] is True))
    r.append(("late stop signal does not", stop_signal(500, 400)["inhibited"] is False))
    r.append(("stopping gets harder as the delay grows",
              stop_signal(500, 100)["margin_ms"] > stop_signal(500, 250)["margin_ms"]))
    r.append(("switching costs more than repeating",
              switch_cost(10, 10)["switch_rt"] > switch_cost(10, 10)["repeat_rt"]))
    r.append(("all-repeat is faster than all-switch",
              switch_cost(20, 0)["mean_rt"] < switch_cost(0, 20)["mean_rt"]))
    u = update([1, 2, 3], [4, 5], capacity=4)
    r.append(("capacity is enforced", len(u["buffer"]) == 4))
    r.append(("the newest survive", u["buffer"][-1] == 5))
    r.append(("displacement is recorded", u["evicted"] == [1]))
    r.append(("an unoverloaded buffer evicts nothing", update([1], [2], capacity=4)["evicted"] == []))
    f = directed_forgetting(list(range(10)), cue="forget")
    i = directed_forgetting(list(range(10)), cue="item")
    r.append(("a list cue costs more than an item cue", f["lost"] > i["lost"]))
    r.append(("a list cue loses the context", f["context_lost"] is True))
    rif = retrieval_induced_forgetting(competitors=3)
    r.append(("practice strengthens the practised item", rif["practiced"] > 0.6))
    r.append(("practice suppresses the rival", rif["rival"] < 0.6))
    r.append(("unrelated categories are untouched", rif["unrelated"] == 0.6))
    r.append(("rif is positive", rif["rif"] > 0))
    return r


def _handler(payload: dict) -> str:
    op = payload.get("op", "rif")
    if op == "stop":
        d = stop_signal(float(payload.get("go_rt", 500)), float(payload.get("delay", 100)))
        return f"stop-signal: {'withheld' if d['inhibited'] else 'escaped'} (margin {d['margin_ms']} ms)"
    if op == "switch":
        d = switch_cost(int(payload.get("repeats", 10)), int(payload.get("switches", 10)))
        return f"switch cost {d['cost']}% (repeat {d['repeat_rt']} ms, switch {d['switch_rt']} ms)"
    if op == "update":
        d = update(payload.get("buffer", []), payload.get("items", []), int(payload.get("capacity", 4)))
        return f"buffer {d['buffer']}, evicted {d['evicted']}"
    d = retrieval_induced_forgetting()
    return (f"practised {d['practiced']}, rival {d['rival']}, unrelated {d['unrelated']} "
            f"→ suppression {d['rif']}")


def _postcondition(out: str) -> bool:
    return any(k in out for k in ("stop-signal", "switch cost", "buffer", "practised"))


SKILL = SkillSpec(
    name="executive", version="2.0.0",
    description="Inhibition, set-shifting, updating, directed forgetting, retrieval-induced forgetting.",
    # Deliberately narrow. A bare "forget" matched "the Ebbinghaus forgetting curve" and routed a
    # factual question into a model of directed forgetting — a matcher must fire on INTENT, not on
    # an incidental word.
    matcher=lambda m: any(w in m.lower() for w in
                          ("inhibit", "stop myself", "switch task", "working memory",
                           "directed forgetting", "retrieval-induced", "can't remember",
                           "cant remember", "tip of my tongue", "suppress a memory")),
    handler=_handler, postcondition=_postcondition, selftest=_selftest, tags=("executive",),
)
