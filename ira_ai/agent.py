"""The agentic loop — a deterministic shell around a probabilistic core.

The architecture every 2026 harness paper converges on, and the one this implements:

    observe -> normalise -> decide -> authorise -> execute -> verify -> record -> stop or repair

with three rules that make it safe rather than merely autonomous:

1. **The model proposes; the harness acts.** No tool call leaves this file without passing the
   registry, which rejects unknown names and missing arguments before anything happens.
2. **Verify observations, not just outputs.** A search that returns text is not an answer; the text
   has to *contain* the thing that was asked. If no sentence in the evidence covers the question's
   terms, the run ends "not grounded" and says so — that is the abstention path, and it is the
   difference between an agent and a confident guesser.
3. **Every loop needs several independent stops.** Here: a skill answered, max steps, a repeated
   query, no new evidence, or grounding achieved. "Run until done" is not a stop condition.

WHY THE PLANNER IS DETERMINISTIC. The only model in this repo is 218k parameters and cannot plan.
Pretending it could would produce a loop that *looks* agentic and is really a coin flip. So the
control flow is code — which is also what the literature recommends: start with the least agentic
architecture that meets the requirement, and add model judgement only where deterministic software
is not enough.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from . import persona as persona_mod
from .emotions import from_read, nearest, profile
from .skills.affect import analyze as _read_affect
from .episodes import Episodes
from .nlg import narrate
from .invent import invent as _invent
from .growth import decide as _growth_decide
from .research import investigate as _investigate, synthesize as _synthesize
from .experiment import Protocol, run as _run_experiment, evaluate as _eval_experiment, report as _report_experiment
from .mood import Mood
from .privacy import Dest, audit_line, classify_text, may_share, redact
from .textutil import STOPWORDS, grounded_sentences
from .speak import Speaker
from .tools import ToolRegistry
from .world import World

QUESTION_START = ("who", "what", "when", "where", "why", "how", "which", "whose", "is ", "are ",
                  "does ", "did ", "can ", "tell me", "explain", "define", "what's", "who's")

#: Questions about US, not about the world. "how is it going?" is a greeting with a question mark,
#: and sending it to a search engine is how a companion starts sounding like a kiosk.
PERSONAL = ("how are you", "how is it going", "how's it going", "what's up", "you there",
            "how do you feel", "are you okay", "good morning", "good night", "miss me")


@dataclass
class Step:
    n: int
    action: str            # "skill" | "plan" | "tool" | "verify" | "compose" | "stop"
    detail: str = ""
    ok: bool = True
    data: object = None


@dataclass
class Run:
    question: str
    mode: str = "conversation"       # skill | research | conversation | abstain
    answer: str = ""
    citations: list = field(default_factory=list)
    grounded: bool = False
    stopped_by: str = ""
    steps: list = field(default_factory=list)
    brief: str = ""
    emotion: str = ""
    callback: str = ""

    def trace(self) -> list:
        return [{"n": s.n, "action": s.action, "ok": s.ok,
                 "detail": redact(s.detail)[:200]} for s in self.steps]


def looks_like_a_question(message: str) -> bool:
    m = message.strip().lower()
    if len(m.split()) < 3:
        return False
    if any(p in m for p in PERSONAL):
        return False
    return m.endswith("?") or m.startswith(QUESTION_START) or " tell me " in f" {m} "


class Agent:
    def __init__(self, tools: ToolRegistry | None = None, skills=None, speaker=None,
                 chat=None, max_steps: int = 4, max_queries: int = 2,
                 mood: Mood | None = None, world: World | None = None,
                 voice: persona_mod.Voice | None = None, clock=None,
                 episodes: Episodes | None = None):
        self.mood = mood if mood is not None else Mood()
        self.world = world if world is not None else World()
        self.voice = voice or persona_mod.Voice()
        self.episodes = episodes if episodes is not None else Episodes()
        self.clock = clock
        self.session: list = []          # this session's turns, for the episode record
        self.session_peak: dict = {}
        self.tools = tools or ToolRegistry()
        self.skills = list(skills or [])
        self.speaker = speaker or Speaker()
        self.chat = chat
        self.max_steps = max_steps
        self.max_queries = max_queries

    # -- the storyline -------------------------------------------------------
    def end_session(self, day: str = "", now: float | None = None):
        """Close the session into an episode: summarise it, score it, keep it if it earned it."""
        ep = self.episodes.record(self.session, peak=self.session_peak,
                                  facts=sorted(self.world.beliefs), day=day, now=now)
        self.session, self.session_peak = [], {}
        return ep

    def storyline(self, days: int = 7) -> str:
        """Quoted: the sentences that carry each day."""
        return self.episodes.storyline(days)

    def invent(self, corpus: str = "", limit: int = 3) -> list:
        """Hypotheses about his world that were in neither the data nor the corpus. Always labelled."""
        text = corpus or " ".join(e.summary for e in self.episodes.recent(30))
        return _invent(self.world.beliefs, text, limit=limit)

    def research(self, question: str, budget: int = 6) -> dict:
        """Multi-part research: decompose, gather per part, report the gaps, cite only what was read."""
        data = classify_text(question)
        decision = may_share(data=data, dest=Dest.EXTERNAL_SERVICE)
        if not decision.allowed:
            return {"question": question, "answer": "I kept this question local because it may contain "
                    "private information. I will not send it to an external search service.",
                    "citations": [], "coverage": 0.0, "gaps": [], "queries": 0,
                    "privacy": audit_line(data, Dest.EXTERNAL_SERVICE, decision)}
        state = _investigate(question, self.tools, budget=budget)
        answer, cites = _synthesize(state)
        return {"question": question, "answer": answer, "citations": cites,
                "coverage": state.coverage(), "gaps": [s.text for s in state.gaps()],
                "queries": state.queries_run}

    def experiment(self, aims: str, *, methods: list, simulators: dict, estimand: str = "",
                   dgm: str = "", expected_if_true: str = "", falsifier: str = "",
                   n_reps: int = 20, seed: int = 0, threshold: float = 0.0) -> dict:
        """Design, run and judge an experiment. The protocol is sealed before anything runs."""
        proto = Protocol(aims=aims, dgm=dgm or "simulation", estimand=estimand or aims,
                         methods=methods, n_reps=n_reps, seed=seed, threshold=threshold,
                         expected_if_true=expected_if_true or f"{methods[0]} performs better",
                         falsifier=falsifier or "the difference is inside the Monte Carlo noise")
        try:
            proto.freeze()
        except ValueError as e:
            return {"error": str(e)}
        result = _run_experiment(proto, simulators)
        _eval_experiment(result)
        return {"report": _report_experiment(result), "verdict": result.verdict,
                "means": result.means, "mcse": result.mcse, "effect": result.effect}

    def growth_plan(self, params: int, tokens: int):
        """Should she grow? Only if the DATA grew. Returns a plan, never a training run."""
        return _growth_decide(params, tokens)

    def written_storyline(self, days: int = 7, seed: int = 0) -> str:
        """Written: the same days, realised as prose that is not in the source."""
        return narrate(self.episodes.recent(days), seed=seed)

    def _callback_line(self, question: str) -> str:
        """A friend references the past at the right moment — by topic, not by date."""
        hits = self.episodes.callback(question)
        if not hits:
            return ""
        ep = hits[0]
        when = "earlier" if not ep.day else ep.day
        return f"last time we talked about this ({when}): {ep.summary[:160]}"

    def _finish(self, run: Run, question: str) -> Run:
        """Shape the computed answer into her voice, and carry the state forward."""
        hour = 12
        try:
            import time as _t
            hour = _t.localtime(self.clock() if self.clock else _t.time()).tm_hour
        except Exception:
            pass
        read = getattr(self, "mood_read", self.mood.read())
        emotion = from_read(read, hour=hour,
                            gap_hours=getattr(self, "gap_hours", 0.0))
        run.emotion = emotion.name
        run.answer = self.voice.shape(run.answer, hour=hour, his_message=question,
                                      mood_pleasure=read.get("pleasure", 0.0),
                                      his_pleasure=read.get("pleasure", 0.0),
                                      empathy=read.get("empathy", "cognitive"),
                                      expression=profile(emotion,
                                                         his_pleasure=read.get("pleasure", 0.0)))
        run.brief = persona_mod.brief(read, self.world.brief(), hour)
        run.callback = self._callback_line(question)
        return run

    # -- routing ---------------------------------------------------------------
    def _skill(self, message: str):
        for s in self.skills:
            try:
                if s.matcher(message):
                    return s
            except Exception:
                continue
        return None

    # -- the loop --------------------------------------------------------------
    def answer(self, question: str) -> Run:
        run = Run(question=question)
        n = [0]
        now = self.clock() if self.clock else None
        # 0. continuity: she carries a mood across turns, and learns his world from what he says
        stamp = self.mood.updated_at
        self.gap_hours = ((now or time.time()) - stamp) / 3600.0 if stamp else 0.0
        self.mood.resent(question)
        self.mood.repair(question)
        self.mood_read = self.mood.note(question, now)
        self.world.remember(question, now)
        self.session.append(question)
        # The session peak is HIS state, not hers. Her mood is deliberately damped by contagion, so
        # using it as the peak meant a session containing "I am devastated" scored 0.30 and never
        # promoted — the promotion rule was effectively dead code.
        his = _read_affect(question)
        if his.get("hits") and his.get("intensity", 0.0) > self.session_peak.get("intensity", 0.0):
            # The label comes from the 33-state repertoire's centroids, not from the coarse octant:
            # an arousal of +0.10 flipped "devastated" into fear because it only looked at signs.
            self.session_peak = {"emotion": nearest((his["pleasure"], his["arousal"],
                                                     his["dominance"])).name,
                                 "pleasure": his["pleasure"],
                                 "arousal": his["arousal"], "dominance": his["dominance"],
                                 "intensity": his["intensity"]}

        def step(action, detail="", ok=True, data=None):
            n[0] += 1
            run.steps.append(Step(n[0], action, detail, ok, data))
            if n[0] > self.max_steps * 3:      # a hard ceiling on the ceiling
                raise RuntimeError("step budget exhausted")
            return ok

        # 1. a skill that can answer needs no tools at all
        skill = self._skill(question)
        if skill is not None:
            try:
                result = skill.handler({"message": question})
                ok = bool(skill.postcondition(result)) if skill.postcondition else True
            except Exception as e:
                result, ok = None, False
                step("skill", f"{skill.name} raised {type(e).__name__}", False)
            if ok and result:
                run.mode = "skill"
                run.grounded = True
                step("skill", f"{skill.name} answered", True)
                run.answer = self.speaker({"skill": skill.name, "result": result,
                                           "message": question})
                run.stopped_by = "skill answered"
                return self._finish(run, question)
            step("skill", f"{skill.name} produced nothing checkable", False)

        # 2. does this need the outside world?
        if not looks_like_a_question(question):
            run.mode = "conversation"
            step("decide", "not a question — conversational path", True)
            payload = {"skill": None, "result": None, "message": question}
            run.answer = self.speaker(payload)
            run.stopped_by = "conversation"
            return self._finish(run, question)

        # 3. plan: the question itself, then a stripped version of it
        queries = [question.strip().rstrip("?")]
        stripped = " ".join(w for w in question.split() if w.lower() not in STOPWORDS)
        if stripped and stripped.lower() != queries[0].lower():
            queries.append(stripped)
        queries = queries[: self.max_queries]
        outbound_data = classify_text(question)
        privacy = may_share(data=outbound_data, dest=Dest.EXTERNAL_SERVICE)
        if not privacy.allowed:
            run.mode = "abstain"
            run.stopped_by = "privacy boundary"
            run.answer = ("I kept this question local because it may contain private information. "
                          "I will not send it to an external search service.")
            step("privacy", audit_line(outbound_data, Dest.EXTERNAL_SERVICE, privacy), False)
            return self._finish(run, question)
        noun = "query" if len(queries) == 1 else "queries"
        step("plan", f"{len(queries)} {noun}", True, queries)

        # 4. act, observe, verify — and stop on no new evidence
        seen: set = set()
        evidence, citation = [], ""
        for q in queries:
            if q.lower() in seen:
                step("tool", f"repeat query skipped: {q[:40]}", False)
                break
            seen.add(q.lower())
            for tool_name, key in (("web_search", "extract"), ("instant_answer", "text")):
                if tool_name not in self.tools.tools:
                    continue
                res = self.tools.call(tool_name, query=q)
                step("tool", f"{tool_name}({q[:40]}) -> ok={res.ok} {res.error}", res.ok,
                     res.data)
                if not res.ok or not isinstance(res.data, dict):
                    continue
                text = res.data.get(key) or ""
                if not text.strip():
                    continue
                cites = grounded_sentences(text, question)
                step("verify", f"{len(cites)} grounded sentence(s) in {len(text)} chars",
                     bool(cites))
                if cites:
                    evidence, citation = cites, res.data.get("url", "")
                    break
            if evidence:
                break

        # 5. abstain honestly when the evidence does not cover the question
        if not evidence:
            run.mode = "abstain"
            run.stopped_by = "no grounded evidence"
            run.answer = ("I looked, and the sources I can reach did not contain an answer to that. "
                          "I would rather say so than assemble a sentence that sounds like one.")
            step("stop", "abstain: no grounded evidence", False)
            return self._finish(run, question)

        run.mode = "research"
        run.grounded = True
        run.citations = [citation] if citation else []
        body = " ".join(evidence)
        run.answer = (f"{body}\n\nSource: {citation}" if citation else body)
        step("compose", f"{len(body)} chars, {len(run.citations)} citation(s)", True)
        run.stopped_by = "grounded answer"
        return self._finish(run, question)
