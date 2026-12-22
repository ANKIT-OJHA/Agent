# Research Agent + Harness — Detailed Report
Date: 22 Dec 2026 | Ankit ke personal multi-agent system ke liye
Pipeline: topic -> **research agent (ye wala)** -> script agent -> video agent -> verifier agent (discrepancy check)

## Ek line mein
**Agent = Model + Harness.** Model sirf sochta hai. Harness decide karta hai:
model kya dekhega, kya kar sakta hai, kab rukega, kab tumse poochhega, aur
galti kaise pakdi jayegi. Sirf LLM + tools = chatbot. Ye build harness hai.

## Kyun banaya (galti jo hui thi)
22 Dec ko "hjghg" input par poori research chal gayi, 20 irrelevant sources
(WhatsApp, Bihar Bhumi, Stephen King) aaye, credibility 8/10 mil gayi aur
judge 0/10 se 10/10 flip ho gaya. Teen jad (root cause):
1. Input guardrail/router nahi tha — be-matlab input research tak gaya.
2. Credibility source-count/platform se bani, relevance se nahi.
3. Judge par sanity cap nahi tha — bina saboot ke 10/10 possible tha.
Ye harness teeno ko code-level par rokta hai, prompt-level par nahi.

## Workflow step-by-step (data flow)
```
topic (string)
  |
[1] INTENT     classify_intent() — LLM intent classifier (primary
  |  ROUTER      router). Categories: greeting | capability | clarify
  |            | direct_question | research_task | injection.
  |            Structured JSON {intent, confidence, reason, reply};
  |            confidence < 0.55 ya JSON kharab -> clarify (user se
  |            poochho, guess karke research nahi).
  |            Ankit ki correction: intent LLM judge karega, word
  |            list nahi — "helllo ji", "kya hal chal hia" koi list
  |            cover nahi kar sakti. Deterministic code sirf empty +
  |            obvious injection/secret pre-check (safety model call
  |            par depend nahi). Word lists = OFFLINE fallback only,
  |            source="fallback_wordlist" label ke saath.
  |            "hi, what's your capability" / "tum kya kar sakte ho"
  |            -> capability: canned truthful jawab (LLM ki invented
  |            abilities nahi), research bilkul nahi.
[2] ROUTE      greeting/capability/clarify/injection -> reply, END.
  |            direct_question -> direct (sasta, single agent).
  |            research_task -> planner. Greeting+task = task.
[3] PLANNER    LLM -> {search_query (English, subject only),
  |            sub_questions[3-5]}. JSON kharab ho to deterministic
  |            fallback templates. Planner kabhi crash nahi karta.
[4] RESEARCH   5 platform queries (web, news, site:youtube.com,
  |   WORKERS    site:x.com, site:instagram.com) + 2 sub-question queries.
  |            Har search: timeout 20s + 1 retry, fail -> khaali list.
  |            Relevance filter: subject keywords title/snippet/url mein
  |            match hone chahiye (format words video/youtube/channel
  |            match nahi ginte). Junk drop + count.
  |            Har source: relevance 0-1, quality 0-1 (gov/trusted=1,
  |            normal web=0.7, social=0.4 — social trend signal hai,
  |            proof nahi). Dedupe by URL, best 12 sources hi aage.
  |            Snippet cap 600 chars, instruction-jaisi lines strip
  |            (search result UNTRUSTED data hai).
[5] ANALYZE    LLM sirf findings se: analysis + hook-first script draft,
  |            har factual claim par [n] citation. Sources na hon to
  |            ABSTAIN — bina saboot script nahi, tumse saaf topic maangta
  |            hai. LLM fail ho to extractive fallback (source lines,
  |            koi invented prose nahi).
[6] VERIFIER   (a) Deterministic: har sentence ke citations nikalo,
  |            [99] jaisa invalid citation = issue. Claims list banti hai:
  |            {claim, citations, supported}.
  |            (b) LLM discrepancy check: draft ke woh claims jo findings
  |            mein supported nahi. Dono saaf tabhi passed=True.
[7] CREDIBILITY Formula (anchored, hit-count se nahi):
  |            score = 10 x (0.35*avg_relevance + 0.25*avg_quality
  |                        + 0.20*min(sources,5)/5 + 0.20*citation_coverage)
  |            0 sources = 0/10 hamesha. Social-only sources par issue note.
[8] JUDGE      4 eval criteria, har ek 0-10. Sanity caps:
  |            sources nahi -> max 2.0; credibility <5 -> max cred+2;
  |            verifier fail -> max 6.0. Judge ka reply parse na ho to
  |            score 0 — unparseable judge KABHI pass nahi karta.
  |            Approved tabhi jab avg >=7 AUR verifier pass AUR cred >=5.
[9] LOOP/HUMAN needs_revision -> wapas analyze (feedback ke saath),
               max 2 revisions. Budget khatm ya sources nahi ->
               needs_user_input=True + sawaal tumhare liye. Guess nahi.
```

Har step trace mein record hota hai: `{step, ms, detail}`.
`RESEARCH_TRACE_LOG=trace.jsonl` set karo to har run file mein log hoga.

## Output: handoff schema v1 (script/video agent ke liye)
```json
{
  "schema_version": 1, "topic": "...", "route": "research",
  "verdict": "approved|needs_revision|abstained|clarification",
  "needs_user_input": false, "question_for_user": "",
  "sub_questions": [...],
  "sources": [{"title","url","snippet","platform","query",
               "relevance","quality"}],
  "sources_dropped": 21,
  "analysis_and_script_draft": "... [1] ...",
  "claims": [{"claim","citations":[1],"supported":true}],
  "verification": {"passed":true,"issues":[],"unsupported_claims":[],
                   "claims_total":5,"claims_cited":3},
  "credibility": {"score":7.7,"avg_relevance":1.0,"avg_quality":0.62,
                  "citation_coverage":0.5,"platforms":[...],"issues":[]},
  "judgement": {"scores":[...],"average":8.8,"verdict":"approved"},
  "revision_count": 0, "trace": [...],
  "next_agent": "script_agent",
  "next_agent_input": {"script_draft","claims_with_citations","sources",
                       "instruction": "Video sirf cited claims se..."}
}
```
Script/video agent ko dobara research nahi karni — claims + sources
ready milte hain. Verifier agent isi claims list se video ki discrepancy
check karega: video mein jo bola gaya, woh claim list mein hai ya nahi.

## Design choices vs best systems (research: multi-agent-harness-components.md)
| Component | Best systems kya karte hain | Yahan kya kiya |
|---|---|---|
| Orchestration | Anthropic lead agent plan + worker task (objective/format/boundaries) | Planner sub-questions; har node ka ek kaam, structured state |
| Guardrails | OpenAI SDK input/output/tool guardrail + tripwire | Input guardrail research se pehle; output = structured handoff, raw dict nahi |
| Routing | LangGraph conditional edges; simple kaam single agent | clarify/direct/research router — "hjghg" wali galti yahi rukti hai |
| Verification | Anthropic alag CitationAgent har claim source se map karta hai | Claims list + citation validity (code) + discrepancy (LLM) |
| Evals | Code checks pehle, LLM-judge calibrate karke, golden dataset | Credibility/judge caps code mein; golden tests har change par |
| Human-in-loop | LangGraph interrupt(), approve/reject/edit | Low confidence par interrupt() pause + Command(resume) — neeche section |
| Tools | Schema, timeout, output cap, guarded pipeline (DeepSeek) | Search timeout+retry, snippet cap, untrusted-data strip |
| State | Typed state + checkpoint | ResearchState TypedDict, har node sirf apna hissa likhta hai |
| Observability | OpenAI tracing default on | Trace list har run mein + optional JSONL log |
| Retries | Bounded loop, max turns/budget | Revision max 2, search retry 1, recursion_limit backstop |
| Sandbox | Codex sandbox + approval alag; network default off | Agent ke paas file/command tool hi nahi — sirf search + likhna. Keys sirf .env mein, prompt/log mein kabhi nahi |
| Context | Subagent alag context, lead ko compressed result | Best 12 sources hi aage, snippet cap — 20 raw sources nahi |

Chetaavni jo research se mili: Anthropic khud kehta hai multi-agent
~15x token khata hai. Isiliye router hai — simple sawaal direct,
research wala kaam hi poori pipeline.

## Files
- `research_harness.py` — poora harness (guardrail se handoff tak) + CLI
- `agents/_json.py` — LLM JSON parser (ye file missing thi, isiliye purane
  tests import par hi fail ho rahe the — fix ki)
- `tests/test_research_harness.py` — 8 golden tests
- `llm.py` (pehle se) — provider factory + guardrail replies; Groq default
  `openai/gpt-oss-120b` (llama-3.3-70b-versatile Aug 2026 mein band)
- `tools/search.py` (pehle se) — Tavily agar key ho, warna DuckDuckGo

## Tests — khud chalaye, saboot
Mock LLM + fake search (koi key/network nahi) — `python tests/test_research_harness.py`:
```
PASS test_ai_news_topic            PASS test_kids_topic_relevant_only
PASS test_bad_citation_never_approved  PASS test_search_failure_abstains
PASS test_direct_route             PASS test_gibberish_clarifies_no_research
PASS test_greeting_and_injection   PASS test_junk_only_abstains
ALL RESEARCH HARNESS TESTS PASS
```
Purane tests bhi: test_guardrails.py 8/8 PASS, test_critic_loop.py PASS.
Kids topic example (mock): 4 relevant sources, 21 junk dropped,
credibility 7.7/10, judge 8.8/10, verdict approved, next_agent=script_agent.
Junk-only: credibility 0, judge <=2, verdict abstained, tumse sawaal.
Bad citation [99]: kabhi approved nahi, revision budget ke baad human ask.

Real search test (DuckDuckGo, mock LLM): search chala, 27 irrelevant
results drop hue, sirf 1 source bacha, credibility 4.6, verdict
needs_revision — matlab system ne kamzor saboot par approve nahi kiya.
Uske baad DuckDuckGo rate-limit par gaya; harness crash nahi hua,
abstain path liya. Ye sahi behaviour hai, lekin search quality
DuckDuckGo par kamzor hai — Tavily key ho to behtar hoga.

Live NVIDIA test: key chat mein share hui thi lekin is build session ko
value nahi mili, isliye live LLM test nahi ho paya — mock ko real nahi
keh raha. Tum `.env` mein key daal kar khud chala sakte ho (neeche).
Chat mein share ki gayi key ko baad mein regenerate kar lena achha rahega.

## Kaise chalao (local, GitHub push nahi kiya)
```powershell
cd multi-agent-system
# .env mein: NVIDIA_NIM_API_KEY=<tumhari key>  aur  LLM_PROVIDER=nvidia
python research_harness.py "kids YouTube channel ke liye video topic chahiye"
python research_harness.py "aaj ki AI news par research karke script banao"
python tests\test_research_harness.py
```
Code se: `from research_harness import run_research; out = run_research(topic)`

## Aage kaise badhayein (script + video + verifier)
1. Script agent: `next_agent_input` lo, script ko final karo — sirf
   claims list wale facts, naya fact jodna hai to research dobara.
2. Video agent: script se scenes/voiceover; har scene kis claim par hai,
   ye mapping rakho.
3. Verifier agent: video transcript ke claims nikalo, research ki claims
   list se match karo — jo match na ho woh discrepancy, video rukega.
4. Baad mein: parallel platform workers, LangGraph interrupt() se
   Streamlit mein resume, long-term memory, tracing platform, Tavily.

## Limitations (imaandari se)
- Live LLM (NVIDIA/Groq/Gemini) ke saath end-to-end test is session mein
  nahi hua; mock LLM deterministic hai, asli model ka JSON kabhi kharab
  aa sakta hai — parser + fallback usi ke liye hain, par asli test baki hai.
- Relevance keyword-based hai; synonym/Hindi transliteration par miss
  ho sakta hai. Embedding-based relevance agla step hai.
- DuckDuckGo free search kamzor/rate-limited hai; site:x.com aur
  site:instagram.com aksar khaali aate hain (fallback query hai).
- Credibility formula heuristic hai, calibrated nahi — asli runs dekh
  kar weights tune karne honge.
- Human-in-loop interrupt/resume lag gaya (neeche); checkpointer abhi InMemorySaver hai — restart par paused thread kho jayega, production mein SQLite/Postgres saver lagao.


## Harness internals — best systems andar se kaise verify/filter karte hain
(Ankit ka sawaal: sirf components nahi, internals — small talk kaise
filter hota hai, verification kaise hoti hai.)

- **OpenAI Agents SDK**: guardrail ek chhota function/classifier agent
  hai jo main agent ke aas-paas chalta hai; verdict =
  `GuardrailFunctionOutput{tripwire_triggered}`. Input guardrail
  pehle agent par, output guardrail final agent par, tool guardrail
  har tool call par. Blocking mode (`run_in_parallel=False`) mein
  guardrail pehle complete hota hai — tripwire par mehenga model
  start hi nahi hota; parallel mode latency bachata hai lekin tokens
  kharch ho sakte hain. Handoff = model ka tool call jo active agent
  badal deta hai (triage agent intent dekh kar specialist ko bhejta
  hai — routing bhi LLM judgement hai, word list nahi).
  Source: https://openai.github.io/openai-agents-python/guardrails/
- **Anthropic research system**: lead agent query ko classify karke
  (depth-first / breadth-first / straightforward) subagent fan-out
  size decide karta hai — simple query par 1 subagent, complex par
  zyada (bounded). Har subagent ko objective + output format +
  boundaries milti hain, apna context, facts-only report. End mein
  alag CitationAgent har claim ko source se map karta hai (text
  badalta nahi, sirf citations jodta hai). Evals: LLM judge factual
  accuracy, citation accuracy, completeness, source quality score
  karta hai; shuruaat ~20 golden queries se.
  Sources: https://www.zenml.io/llmops-database/building-production-multi-agent-research-systems-with-claude
  aur https://jc-aiwiki.pages.dev/claude-ai/anthropic-cookbook-research-agent-prompts
- **LangGraph**: routing conditional edges se hoti hai — router node
  (LLM structured output, validated enum state mein likhta hai) aur
  edge sirf woh enum padh kar next node chunta hai. Router kaam nahi
  karta, sirf decide karta hai; branching state mein dikhti hai,
  trace/debug asaan. LLM-based routing flexible hai lekin ek extra
  call ki latency/cost leti hai.
  Sources: https://psssnikhil.github.io/ai-engineering-hub/build/module-12-multi-agent-systems/lessons/05-supervisor-and-router-patterns/
  aur https://www.krishnaik.in/ai-tutorials/generative-and-agentic-ai/multi-agent-systems
- **DeepSeek Harness** (local test, 2026-12-22): sab plugin hai —
  model adapter, tools, session, sandbox, scheduler; tool call ke
  aas-paas guard pipeline plugin se judti hai. Lekin preview hai,
  SAFETY.md khud kehta hai security audit nahi hua — design seekha,
  code adopt nahi kiya. Report: workspace/research/deepseek-harness-test.md

### Lessons jo yahan apply kiye
1. Small talk/intent filter = LLM classifier (OpenAI triage/handoff +
   LangGraph structured-enum router jaisa), word list sirf offline
   fallback. Classifier blocking hai (research se pehle), OpenAI ke
   blocking guardrail mode ki tarah — greeting par research ke tokens
   kharch hi nahi hote.
2. Capability sawaal alag intent, canned truthful jawab — model apni
   abilities invent nahi kar sakta.
3. Verification alag agent (Anthropic CitationAgent pattern): hamara
   verifier claims ko citations se map + discrepancy check karta hai,
   judge sanity caps ke saath; unparseable judge kabhi pass nahi.
4. Fan-out bounded: planner sub-questions capped, sources best 12,
   revision loop max 2 — Anthropic ki bounded-budget discipline.
5. Cost sach: intent classifier = har message par 1 extra chhoti LLM
   call (latency + tokens). Badle mein greeting/gibberish par poori
   research pipeline (7+ calls + searches) bachti hai. Free-tier
   model par ye sasta padta hai; paid model par classifier ke liye
   chhota/fast model alag se lagana behtar hoga (abhi same model).


## Supervisor gatekeeper + interrupt + saaf UI (2026-12-22, Ankit)
Ankit ki direction: "supervisor agent ko lage ki ye aage bhejne ke
liye nahi hai to nahi bhejna — wahi supervisor handle kare."

- `agents/supervisor.py` — pehla node, gatekeeper. LLM intent
  judgement (`classify_intent`, structured JSON + confidence):
  - greeting/capability/direct_question/injection -> supervisor
    KHUD handle karta hai, `delegated=False`, koi worker/search/
    script/judge nahi chalta.
  - clarify / low-confidence / weird -> delegate NAHI, guess NAHI.
    `ask_user` node LangGraph `interrupt()` se graph ko
    checkpoint/thread par rokta hai, user se poochhta hai;
    `Command(resume=answer)` wahi se resume, supervisor clarified
    topic dobara judge karta hai. Max 2 clarification rounds, phir
    supervisor khud band karta hai.
  - Sirf `research_task` confidence >= 0.55 par delegate hota hai
    (orchestrator plan -> workers -> verifier/credibility/judge).
    Orchestrator ab classify nahi karta, sirf delegated task plan
    karta hai (`OrchestratorAgent.plan`).
- Dono pipeline ek jaise: `personal_graph.PersonalAgent`
  (run/resume, thread_id) aur `research_harness.ResearchHarness`
  (run/resume). Checkpointer default InMemorySaver; durable saver
  pass kar sakte ho. interrupt node mein interrupt() sabse pehle —
  resume par node shuru se chalta hai, isliye usse pehle side-effect
  nahi (LangGraph recipe, harness-deep-code-analysis.md).
- UI (`app.py` + `ui_format.py`): Ankit ki shikayat — 'hello' par
  "Report taiyaar hai, orchestrator ne kaam baanta, script writer
  draft" kyun dikhe? Ab greeting/capability/direct/clarify =
  sirf clean chat reply, koi report/steps/scores/sources nahi.
  Research par pehle saaf final answer, sources uske baad, internal
  steps/scores sirf collapsed "Details" expander mein. Interrupt
  par agla chat message usi thread par resume hota hai.
- Tests: `tests/test_supervisor.py` (supervisor handled = zero
  worker calls/search, injection deterministic block, research
  delegates, low-confidence interrupt+resume dono pipeline) aur
  `tests/test_ui_format.py` (hello clean, research details alag).
