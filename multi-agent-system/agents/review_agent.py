"""Review agent — INDEPENDENT authenticity checker (Ankit, 2026-12-22).

Ankit: "jo agent kuch bhi bana ke bheje, ek review agent ke paas jaye,
wo verify kare ki jo cheezein isne banayi hain wo authentic hain."

Deep analysis of the old checkers (why this replaces them, not adds
another shallow layer on top):
  - old VerifierAgent only checked task/structure, never claim<->source.
  - old CredibilityAgent asked the LLM for a free-text unsupported list
    against the writer's own findings prose; citations were counted,
    never validated; score formula could still bless thin evidence.
  - research_harness.verify() marked a claim "supported" if it merely
    had a citation number in range — content was never compared, an
    invented number with a valid-looking [1] passed, uncited factual
    claims passed as long as SOME claim was cited, and unsupported
    claims stayed in the draft shown to the user.
  - Neither checked source quality/freshness with dates, neither
    removed anything, and the judge trusted their scores.

Review agent design (deterministic first, LLM second, fail closed):
  1. Split draft into claim units; map every claim to its citations.
  2. Deterministic checks that no LLM can overrule:
       - citation number out of range        -> bad_citation
       - number/date in claim absent from the CITED source
         (present in another source = wrong citation; present
         nowhere = invented)                 -> contradicted/unsupported
       - factual claim with no citation       -> unsupported
         (LLM may rescue only by marking it not_factual: hook/CTA/
         opinion/scene direction)
  3. One independent LLM call re-checks each remaining claim against
     ONLY the cited source snippets (never the writer's scores or
     findings prose): supported | unsupported | contradicted |
     not_factual. Unparseable/failed review = unverified = NOT passed.
  4. Source quality (trusted/social/other) + freshness (explicit date
     in source metadata/snippet only — never invented; unknown stays
     unknown) feed a credibility score anchored to supported-claim
     ratio, so irrelevant/weak sources cannot score high.
  5. Unsupported/contradicted/badly-cited sentences are REMOVED from
     the cleaned draft that reaches the user/next agent, and concrete
     per-claim feedback goes back to the writer for a bounded revision
     loop. If evidence is absent/thin the verdict is abstain/ask-user,
     never a confident pass.
"""
from __future__ import annotations

import datetime as _dt
import re
import urllib.parse

from langchain_core.messages import HumanMessage

from agents._json import parse_json
from llm import RateLimitExhausted, ask_llm

_TRUSTED = (".gov", ".gov.in", ".edu", "reuters.com", "apnews.com", "bbc.",
            "anthropic.com", "openai.com", "googleblog.com", "microsoft.com",
            "irdai.gov.in", "pib.gov.in", "who.int", "nature.com")
_SOCIAL = ("x.com", "twitter.com", "instagram.com", "facebook.com",
           "youtube.com", "youtu.be", "tiktok.com")
_LABEL = re.compile(
    r"^(hook|scene\s*\d*|voiceover|vo|payoff|ending( question)?|cta|title|"
    r"description|hashtags?|note|caption|analysis|script|report)\s*[:\-]\s*",
    re.I)
_SKIP_LINE = re.compile(
    r"^(hashtags?|title|description)\s*[:\-]|^#|^\[.*\]$", re.I)
_STOP = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "hai",
         "hain", "kya", "ke", "ki", "ka", "mein", "se", "par", "aur",
         "ye", "yeh", "is", "are", "was", "were", "for", "with", "that",
         "this", "it", "bhi", "ko", "ne", "ek", "ho", "hoga", "karta",
         "karti", "kar", "raha", "rahi", "gaya", "gayi"}
_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep",
     "oct", "nov", "dec"], 1)}


def source_quality(url: str) -> float:
    host = urllib.parse.urlparse(url or "").netloc.lower()
    if not host:
        return 0.0
    if any(t in host for t in _TRUSTED):
        return 1.0
    if any(s in host for s in _SOCIAL):
        return 0.4          # social = trend lead, not proof
    return 0.7


def _parse_date(text: str):
    """Explicit date only (ISO, '21 Dec 2026', 'Dec 21, 2026')."""
    text = str(text or "")
    m = re.search(r"(20\d{2})-(\d{1,2})-(\d{1,2})", text)
    if m:
        try:
            return _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    m = re.search(r"\b(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(20\d{2})", text, re.I)
    if m:
        return _dt.date(int(m.group(3)), _MONTHS[m.group(2).lower()[:3]],
                        int(m.group(1)))
    m = re.search(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(\d{1,2}),?\s+(20\d{2})", text, re.I)
    if m:
        return _dt.date(int(m.group(3)), _MONTHS[m.group(1).lower()[:3]],
                        int(m.group(2)))
    return None


def enrich_source(source: dict, today: _dt.date | None = None) -> dict:
    """Add quality + freshness. Date from metadata/snippet/title only;
    if none is stated, freshness is honestly 'unknown'."""
    today = today or _dt.date.today()
    s = dict(source or {})
    s["quality"] = s.get("quality", source_quality(s.get("url", "")))
    date = None
    for field in ("published_date", "date", "published", "snippet", "title"):
        date = _parse_date(s.get(field, ""))
        if date:
            break
    s["published_date"] = date.isoformat() if date else None
    if date is None:
        s["freshness"], s["age_days"] = "unknown", None
    else:
        age = max(0, (today - date).days)
        s["age_days"] = age
        s["freshness"] = "fresh" if age <= 30 else (
            "recent" if age <= 365 else "stale")
    return s


def split_claims(draft: str) -> list[str]:
    """Sentence/line units, keeping original text for clean removal."""
    units = []
    for line in str(draft or "").splitlines():
        line = line.strip(" -*\t")
        if not line:
            continue
        for sent in re.split(r"(?<=[.!?।])\s+", line):
            sent = sent.strip(" -*\t")
            if len(sent) >= 15:
                units.append(sent)
    return units


def _numbers(text: str) -> set[str]:
    """Numbers/dates in a claim, normalised (commas/₹/% stripped).
    Citation markers [n] are NOT claim numbers."""
    text = re.sub(r"\[\d+\]", " ", str(text or ""))
    out = set()
    for raw in re.findall(r"\d[\d,]*(?:\.\d+)?", text):
        norm = raw.replace(",", "").rstrip(".")
        if norm.endswith(".0"):
            norm = norm[:-2]
        out.add(norm.lstrip("0") or "0")
    return out


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", str(text or "").lower())
            if len(w) >= 3 and w not in _STOP}


class ReviewAgent:
    """Independent reviewer. Does not trust writer/judge scores; it is
    never shown them. verdict: approved | needs_revision | abstained."""

    def __init__(self, llm, today: _dt.date | None = None):
        self.llm = llm
        self.today = today

    # ------------------------------------------------------------- core
    def review(self, state: dict) -> dict:
        draft = state.get("draft", "") or ""
        sources = [enrich_source(s, self.today)
                   for s in state.get("sources", []) or []]
        if not sources:
            review = {"verdict": "abstained", "passed": False,
                      "claims": [], "flagged": [],
                      "issues": ["No relevant sources — authenticity "
                                 "verify karne ko saboot hi nahi"],
                      "feedback": "Pehle relevant sources lao; bina "
                                  "saboot ke koi claim mat likho."}
            return self._out(state, review, sources, draft,
                             credibility_score=0.0)
        claims = self._map_claims(draft, sources)
        self._llm_adjudicate(claims, sources)
        flagged = [c for c in claims
                   if c["verdict"] in ("unsupported", "contradicted",
                                       "bad_citation", "unverified")]
        factual = [c for c in claims if c["verdict"] != "not_factual"]
        supported = [c for c in factual if c["verdict"] == "supported"]
        issues = [f"{c['verdict']}: {c['claim'][:100]}"
                  + (f" ({c['reason']})" if c.get("reason") else "")
                  for c in flagged]
        if factual and not supported:
            issues.append("Ek bhi claim source se supported nahi")
        if len(sources) < 2 or all(s["quality"] <= 0.4 for s in sources):
            issues.append(
                "⚠️ Weak source base: "
                + (f"sirf {len(sources)} source" if len(sources) < 2
                   else "saare sources social/homepage type ke")
                + " — authenticity pakki nahi, aur sources chahiye")
        passed = bool(factual) and not flagged
        verdict = "approved" if passed else "needs_revision"
        if not factual:
            verdict, passed = "needs_revision", False
            issues.append("Draft mein koi verifiable factual claim nahi")
        cleaned = self._cleaned_draft(draft, flagged)
        if not cleaned.strip():
            cleaned = ("Review mein koi claim source se verify nahi hua, "
                       "isliye bina saboot wala draft nahi bhej raha. "
                       "Topic thoda saaf karke bhejo, main dobara "
                       "research karunga.")
            verdict = "abstained"
        feedback = "; ".join(
            f"Claim hatao ya sahi source se cite karo: \"{c['claim'][:90]}\""
            f" [{c['verdict']}]" for c in flagged[:6])
        for c in claims:      # compat: old handoff used supported:bool
            c["supported"] = c["verdict"] == "supported"
        review = {"verdict": verdict, "passed": passed, "claims": claims,
                  "flagged": flagged, "issues": issues,
                  "feedback": feedback,
                  "claims_total": len(factual),
                  "claims_supported": len(supported),
                  "support_ratio": round(len(supported) / len(factual), 2)
                  if factual else 0.0}
        score = self._credibility(sources, review, state)
        return self._out(state, review, sources, cleaned,
                         credibility_score=score)

    # ---------------------------------------------------------- mapping
    def _map_claims(self, draft, sources):
        claims = []
        all_numbers = [_numbers(f"{s.get('title','')} {s.get('snippet','')}")
                       for s in sources]
        for unit in split_claims(draft):
            cites = [int(n) for n in re.findall(r"\[(\d+)\]", unit)]
            valid = [n for n in cites if 1 <= n <= len(sources)]
            body = _LABEL.sub("", unit).strip()
            claim = {"claim": unit, "citations": valid,
                     "all_citations": cites, "verdict": None, "reason": ""}
            if _SKIP_LINE.search(unit) or unit.rstrip().endswith("?"):
                claim["verdict"] = "not_factual"     # hook/CTA/title/tags
            elif cites and len(valid) != len(cites):
                claim.update(verdict="bad_citation",
                             reason=f"Invalid citation {cites}: sirf "
                                    f"{len(sources)} sources hain")
            else:
                nums = _numbers(body)
                cited_nums = set().union(
                    *[all_numbers[n - 1] for n in valid]) if valid else set()
                missing = nums - cited_nums
                if missing and valid:
                    elsewhere = [i + 1 for i, ns in enumerate(all_numbers)
                                 if missing & ns]
                    claim.update(
                        verdict="contradicted" if not elsewhere
                        else "unsupported",
                        reason=f"Number/date {sorted(missing)} cited source "
                               f"mein nahi"
                               + (f"; source {elsewhere} mein hai — galat "
                                  f"citation" if elsewhere else
                                  "; kisi source mein nahi — invented lagta hai"))
                elif missing and not valid:
                    claim.update(verdict="unsupported",
                                 reason=f"Number/date {sorted(missing)} bina "
                                        f"citation ke")
                elif not valid:
                    claim["pending_uncited"] = True  # LLM may say not_factual
                else:
                    words = _content_words(re.sub(r"\[\d+\]", "", body))
                    src_words = set().union(*[
                        _content_words(f"{sources[n-1].get('title','')} "
                                       f"{sources[n-1].get('snippet','')}")
                        for n in valid])
                    claim["overlap"] = round(
                        len(words & src_words) / len(words), 2) if words else 0
                    claim["pending_cited"] = True
            claims.append(claim)
        return claims

    def _llm_adjudicate(self, claims, sources):
        pending = [c for c in claims
                   if c.get("pending_cited") or c.get("pending_uncited")]
        if not pending:
            return
        if self.llm is None:
            for c in pending:
                c.update(verdict="unsupported" if c.get("pending_uncited")
                         else "unverified",
                         reason="Review LLM available nahi — fail closed")
            return
        listing = []
        for i, c in enumerate(pending, 1):
            cited = "\n".join(
                f"  [{n}] {sources[n-1].get('title','')}: "
                f"{str(sources[n-1].get('snippet',''))[:300]}"
                for n in c["citations"]) or "  (koi citation nahi)"
            listing.append(f"Claim {i}: {c['claim']}\nCited sources:\n{cited}")
        try:
            raw = ask_llm(self.llm,
                "You are an INDEPENDENT review agent doing an authenticity "
                "and discrepancy check. You did not write this draft and "
                "must not trust it. For EACH claim, compare ONLY against "
                "its cited source snippets: supported = snippet actually "
                "says this; contradicted = snippet says something "
                "different; unsupported = snippet does not establish it "
                "(incl. uncited factual claims); not_factual = hook, "
                "question, opinion, CTA or scene direction with no fact. "
                "Reply ONLY JSON: {\"claims\":[{\"i\":1,\"verdict\":"
                "\"supported|unsupported|contradicted|not_factual\","
                "\"reason\":\"short\"}]}",
                "\n\n".join(listing), call_type="review")
        except RateLimitExhausted:
            raise
        except Exception:
            raw = ""
        data = parse_json(raw)
        verdicts = {}
        if isinstance(data, dict) and isinstance(data.get("claims"), list):
            for item in data["claims"]:
                if isinstance(item, dict):
                    try:
                        verdicts[int(item.get("i"))] = (
                            str(item.get("verdict", "")).lower(),
                            str(item.get("reason", ""))[:200])
                    except (TypeError, ValueError):
                        continue
        elif isinstance(data, dict) and "unsupported_claims" in data:
            # Legacy checker reply shape: listed = unsupported, rest ok.
            bad = [str(x).lower() for x in data.get("unsupported_claims") or []]
            for i, c in enumerate(pending, 1):
                hit = any(b and (b in c["claim"].lower()
                                 or c["claim"].lower()[:60] in b)
                          for b in bad)
                # Legacy reviewer saw the whole draft: unlisted uncited
                # = not factual (payoff/moral), unlisted cited = ok.
                verdicts[i] = ("unsupported", "legacy reviewer flag") if hit \
                    else ("not_factual", "") if c.get("pending_uncited") \
                    else ("supported", "")
        for i, c in enumerate(pending, 1):
            verdict, reason = verdicts.get(i, ("", ""))
            if verdict not in ("supported", "unsupported",
                               "contradicted", "not_factual"):
                # Fail closed: an unreviewed claim is never "supported".
                verdict = "unsupported" if c.get("pending_uncited") \
                    else "unverified"
                reason = reason or "Reviewer reply unparseable — fail closed"
            if c.get("pending_uncited") and verdict == "supported":
                verdict, reason = "unsupported", "Factual claim bina citation ke"
            c.update(verdict=verdict, reason=reason)
            c.pop("pending_cited", None); c.pop("pending_uncited", None)

    # ------------------------------------------------------- score/clean
    def _credibility(self, sources, review, state):
        avg_q = sum(s["quality"] for s in sources) / len(sources)
        rels = [s["relevance"] for s in sources if s.get("relevance")]
        avg_rel = sum(rels) / len(rels) if rels else 0.6
        fresh = {"fresh": 1.0, "recent": 0.7, "stale": 0.2,
                 "unknown": 0.5}
        avg_fresh = sum(fresh[s["freshness"]] for s in sources) / len(sources)
        domains = {urllib.parse.urlparse(s.get("url", "")).netloc
                   for s in sources if s.get("url")}
        diversity = min(len(domains), 4) / 4
        count_part = min(len(sources), 5) / 5
        score = 10 * (0.35 * review["support_ratio"] + 0.2 * avg_q
                      + 0.15 * avg_rel + 0.1 * avg_fresh
                      + 0.1 * diversity + 0.1 * count_part)
        if len(sources) < 3:
            # Thin evidence cap: 1 source -> max 4/10, 2 -> max 5/10.
            # (Ankit: sirf [1] Home-YouTube jaisa ek kamzor source
            # script ko credible nahi bana sakta.)
            score = min(score, 3.0 + len(sources))
        if all(s["quality"] <= 0.4 for s in sources):
            score = min(score, 4.0)  # social-only = trend, not proof
        if review["support_ratio"] == 0:
            score = min(score, 2.0)
        return round(max(0.0, min(10.0, score)), 1)

    @staticmethod
    def _cleaned_draft(draft, flagged):
        """Remove flagged sentences; keep everything verified/not-factual."""
        bad = [c["claim"] for c in flagged]
        cleaned = draft
        for sentence in bad:
            cleaned = cleaned.replace(sentence, "")
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip(" \n")

    def _out(self, state, review, sources, cleaned, credibility_score):
        issues = review["issues"]
        cred_issues = []
        if sources and len(sources) < 3:
            cred_issues.append(
                f"⚠️ Weak evidence: sirf {len(sources)} source(s) — "
                "thin evidence, script ko pakka sach mat mano")
        if len(sources) == 1:
            cred_issues.append(
                f"⚠️ Ek hi source hai: {sources[0].get('title','')!r} "
                f"({sources[0].get('url','')}) — homepage/social page "
                "proof nahi hota")
        if sources and all(s["quality"] <= 0.4 for s in sources):
            cred_issues.append("Sources mostly social — trend signal, "
                               "weak proof")
        stale = [s for s in sources if s["freshness"] == "stale"]
        if stale:
            cred_issues.append(f"{len(stale)} source(s) purane (stale) hain")
        verification = {
            "passed": review["passed"], "issues": issues,
            "unsupported_claims": [c["claim"] for c in review["flagged"]],
            "claims_total": review.get("claims_total", 0),
            "claims_cited": review.get("claims_supported", 0)}
        credibility = {
            "score": credibility_score, "source_count": len(sources),
            "platforms": sorted({s.get("platform", "web") for s in sources}),
            "domains": sorted({urllib.parse.urlparse(s.get("url", "")).netloc
                               for s in sources if s.get("url")}),
            "avg_quality": round(sum(s["quality"] for s in sources)
                                 / len(sources), 2) if sources else 0,
            "freshness": [s["freshness"] for s in sources],
            "support_ratio": review.get("support_ratio", 0.0),
            "sources_dropped": state.get("sources_dropped", 0),
            "issues": cred_issues,
            "unsupported_claims": verification["unsupported_claims"]}
        return {"review": review, "claims": review["claims"],
                "verification": verification, "credibility": credibility,
                "sources": sources, "draft": cleaned, "report": cleaned,
                "script": cleaned,
                "review_feedback": review["feedback"],
                "messages": [HumanMessage(
                    content=f"[review] {review['verdict']} "
                            f"{review.get('claims_supported', 0)}/"
                            f"{review.get('claims_total', 0)} claims supported, "
                            f"credibility {credibility_score}/10")]}
