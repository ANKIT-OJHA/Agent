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
[1] SUPERVISOR route_request() — routing BY AGENT DESCRIPTION
  |  (registry) (Ankit: "agents me description hote hai, jab kuch
  |            bhi pucha jayega to wo agent ke description pe route
  |            hoga, jaise tumhara system prompt hai"). Har agent ka
  |            AgentCard (agents/registry.py): name, description,
  |            capabilities, inputs/outputs, requires/produces.
  |            Supervisor ka system prompt inhi descriptions se
  |            generate hota hai; LLM plan deta hai — ordered agents
  |            jinki description request se match kare. Koi intent
  |            category nahi, koi specific example nahi.
[2] DISPATCH   plan=[supervisor]/[direct_answer] -> supervisor khud
  |            handle, END. Unclear/gibberish -> ask once (interrupt).
  |            Baaki plan_queue order mein execute hota hai; har
  |            agent node registry se banta hai.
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
  - clarify / low-confidence / weird -> `ask_user` node LangGraph
    `interrupt()` se graph ko checkpoint/thread par rokta hai.
    Clarify AT MOST ONCE, aur sawaal specific hota hai (understood
    part reflect karta hai, generic 'Samajh nahi aaya' template
    kabhi repeat nahi). User restate kare to best interpretation
    par aage badhta hai — Ankit clarify-loop defect
    ('kids ke liye you tube chanel banao' -> generic clarify,
    'Kids chanel ke liye ache topic btao' -> wahi clarify) yahi
    fix karta hai. Classifier prompt mein Hinglish few-shot hain
    (chanel/btao/banao typos = clear request), structured JSON mein
    `understood`/`best_intent`/`account_creation` bhi aata hai.
  - `research_task` confidence >= 0.55 par, YA plausible research
    (best interpretation research + real topic words) confidence
    >= 0.35 par delegate hota hai. 'channel banao' par topics/
    script/plan milta hai + honest note ki account khud create/
    upload nahi kar sakte.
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

## Review agent + Video agent (2026-12-22, Ankit)
Ankit: "jo agent kuch bhi bana ke bheje, ek review agent ke paas jaye,
wo verify kare ki cheezein authentic hain" — phir verified script se
video agent proper ANIMATED video banaye, "photo background par music/
audio" wala nahi.

### Purane checker ki deep kamzori (isliye replace, upar ek aur layer nahi)
- VerifierAgent sirf task/structure dekhta tha, claim<->source kabhi nahi.
- CredibilityAgent writer ki apni findings prose par free-text
  unsupported list mangta tha; citations gine jate the, validate nahi.
- research_harness.verify() citation number range mein ho to claim
  "supported" maan leta tha — invented number valid-looking [1] ke
  saath pass ho jata, uncited factual claim bhi pass agar koi ek claim
  cited ho, aur unsupported claim draft mein user tak pahunchta tha.
- Source quality/freshness (date) check hi nahi hota tha; judge inhi
  scores par bharosa karta tha.

### Review agent (`agents/review_agent.py`) — independent, fail-closed
Pipeline: script_writer/analyze -> REVIEW -> judge -> (approved) video.
1. Draft claim units mein tootta hai, har claim apne citations se map.
2. Deterministic checks, LLM overrule nahi kar sakta: citation range
   se bahar = bad_citation; claim ka number/date cited source mein
   nahi = contradicted (dusre source mein hai to galat citation,
   kahin nahi to invented); bina citation factual claim = unsupported
   (LLM sirf not_factual bolkar bacha sakta hai: hook/CTA/opinion).
3. Ek independent LLM call har bache claim ko SIRF cited source
   snippets se compare karta hai (writer ke scores/findings reviewer
   ko dikhte hi nahi): supported/unsupported/contradicted/not_factual.
   Reviewer reply unparseable = unverified = pass NAHI.
4. Source quality (trusted/social/other) + freshness (sirf explicit
   date se; date nahi to honestly "unknown", invent nahi) +
   supported-claim ratio se credibility score — kamzor/irrelevant
   source high score nahi le sakta.
5. Unsupported/contradicted/badly-cited sentences cleaned draft se
   HAT jati hain (user/next agent tak nahi pahunchti), per-claim
   feedback writer ko bounded revision loop (max 2) mein jata hai;
   budget khatm ya saboot nahi = abstain/ask-user. Judge quality
   score karta hai lekin review fail ko overrule nahi kar sakta
   (hard gate, dono pipeline). Ek review call purane verifier+
   credibility do calls ki jagah — Groq TPM bhi bachta hai.
   `agents/verifier.py` ab sirf compatibility shim hai.

### Video agent (`agents/video_agent.py`) — animated only, fake kabhi nahi
Sirf review-approved script andar aata hai (warna blocked_unverified).
1. Scene breakdown deterministic: har scene ki voiceover line script
   se hi (naya fact video stage par ghus hi nahi sakta), timing
   ~2.2 words/sec, visual prompt (moving characters, 9:16, no text),
   caption, citations scene ke saath.
2. Provider pluggable interface: `VIDEO_PROVIDER=none` (default) =
   ready-to-film scene pack (JSON+MD+SRT captions) + saaf
   "generation pending"; `command` = user ka apna generator CLI
   (`VIDEO_PROVIDER_CMD`, {prompt}/{duration}/{out}, bina shell);
   `mock` = sirf tests (ffmpeg test pattern, har jagah TEST label).
   Unknown provider par API invent nahi karte — pending bolte hain.
3. Clips aayein to pehle MOTION GATE: har clip ka frame-difference
   score; static/photo-motion clip (photo par music) assembly se
   pehle reject. Phir ffmpeg: 1080x1920/30fps normalize, concat,
   captions burn, voiceover audio mux (user ki recording ho to;
   na ho to clip audio/silent track + verifier flag, jhoothi
   narration nahi).
4. Video verifier: har clip mein real motion, caption<->voiceover
   sync, timeline bina gap, duration script se match, 9:16, audio
   stream + voiceover full-length, aur video ki har line verified
   claims se (unverified line = reject). Verifier reject kare to
   status rejected_by_verifier, video deliver nahi hota.
5. UI saaf: final jawab + sources; video ready ho to player, pending
   ho to scene-pack caption; review/video details collapsed Details
   expander mein. Output `video_output/<run>/` (gitignored).

### Tests
`tests/test_review_video.py` (16): authentic pass, invented claim
(valid citation ke saath) pakda+hata, bad citation, number
discrepancy (2x vs 5x), uncited fact, no-source abstain, unparseable
reviewer fail-closed, freshness/quality, bounded revision + ask-user
(judge 10/10 bhi review fail ko nahi bacha paya), approved pipeline
scene-pack pending, unverified script blocked, static photo+music
reject (frame diff), mock animated assemble+verify (9:16/audio/
motion/captions), verifier static final reject. Poori suite
(8 files) pass. Imaandari: live LLM/provider call nahi hua (key
nahi); review mock LLM se, video mock/static ffmpeg fixtures se
test hai. Asli animated generation ke liye provider configure
karna hoga — tab tak scene pack + pending, yahi sach hai.


### Conversation state/memory fix (2026-12-22, Ankit defect)
Defect exact: 'Brave Little Elephant Saves the Forest' script ke
baad 'iss script ka use krke vedio bano animetated' -> system ne
nayi research karke Goa travel-promo script invent ki, script paste
karne/platform/pricing poochha. Deep analysis root causes:
1. app.py har non-interrupt message par `uuid4()` naya thread_id
   banata tha — checkpointer mein state tha hi, par har turn naya
   thread, matlab memory kabhi reuse nahi hui.
2. Supervisor/classifier ko prior work ka context nahi milta tha;
   followup intents the hi nahi, to 'video banao' research_task ban
   gaya aur poori pipeline nayi script likh gayi.
3. Handled/clarify turns `sources=[]`/`draft=reply` se stored
   artifact mita dete the; script ka koi canonical field nahi tha.
4. Checkpointer sirf InMemorySaver — restart = sab bhool jao.
5. Capability jawab purana tha ('Main video khud nahi banata').
6. Ek hi kamzor source ([1] Home-YouTube) credibility ko rok nahi
   pata tha.

Fix: ek thread_id poori chat; `state["script"]` canonical artifact
(+sources/review/claims/video/artifact_topic/pending_action/
last_action/turn_count) checkpoint mein; supervisor classifier ko
prior-work summary deta hai, followup_video/review/rewrite/show
intents stored script par route hote hain (video sirf review-
approved se, warna pehle review phir pending video); script na ho
to ask + pending_action yaad; naya topic artifacts reset; ambiguous
par interrupt-ask; handled/clarify artifact kabhi nahi mitate;
`checkpoint_store.SqliteCheckpointSaver` (LangGraph serde snapshot
sqlite mein, app default agent_state.sqlite) restart persistence;
UI current-script context line; capability jawab updated; review
weak-evidence: 1 source credibility max 4/10, social-only max 4/10,
flag issues mein saaf dikhta hai.
Tests: tests/test_state_memory.py (9) — exact elephant sequence
(script-writer/research dobara nahi, Goa/paste/pricing nahi, video
scenes usi script se), review follow-up, greeting memory, new-topic
reset, ambiguous ask, no-script ask+pending, sqlite restart,
weak-source flag, capability. Poori suite 9 files pass. Imaandari:
live LLM call nahi hua (key nahi), mock classifier context-aware
hai; asli LLM par followup routing prompt par nirbhar hai.


### Registry routing redesign (2026-12-22, Ankit)
Ankit ki correction: routing intent categories / specific prompts se
nahi hogi — "agents me description hote hai, jab kuch bhi pucha
jayega to wo agent ke description pe route hoga, jaise tumhara system
prompt hai, agents tools aur different description diya gaya hai
tumhe, same usi tarah ka."

Design:
- `agents/registry.py`: `AgentCard` (name, description, capabilities,
  inputs, outputs, requires, produces, limitations, handler) +
  `AgentRegistry` (register/bind/describe_for_prompt/capability_reply).
  Built-in agents: supervisor, direct_answer, orchestrator, research,
  topic_picker, script_writer, review, judge, video.
- Supervisor system prompt registry se generate hota hai (tools-list
  style) + general principles (any language/typos, subject+output,
  clarify sirf gibberish/no-subject, requires respect karo, prior
  work reuse karo, naya subject reset). Koi domain example, koi user
  phrasing, koi category list prompt mein nahi.
- LLM plan deta hai: {action, agents[], confidence, understood,
  uses_prior_work, asks_capabilities, show_existing_work,
  account_creation, reply}. Code validate karta hai: sirf registered
  agents, plausible-confidence par clear request proceed (clarify
  loop nahi), clarify at most once, empty/injection deterministic
  guardrail, word lists sirf labelled offline fallback.
- Gates code mein (card requires se): prior work na ho to ask +
  pending_agents yaad; video sirf review-approved script se (approval
  na ho to review+judge pehle insert); revised script dobara
  review+judge. Judge needs_revision par writer->review->judge queue
  mein dobara, video se pehle; unapproved par video queue se hat-ta.
- Graph dispatch: dono graphs (personal_graph, research_harness) ke
  nodes registry cards se bante hain; dispatch plan_queue order mein
  chalata hai. Naya agent = card+handler register; supervisor prompt,
  graph node, capability jawab — teeno mein khud aa jata hai, routing
  code change zero. Capability jawab bhi descriptions se generate
  hota hai, model abilities invent nahi kar sakta.
- `intent` field ab sirf plan se derived reporting label hai
  (derive_intent_label), routing us par kabhi depend nahi karti.
- Ek asli bug is redesign mein pakda: router prompt lamba hai
  (saari descriptions), purana prompt-truncation use kaat deta tha —
  judge/video descriptions gayab ho jati. Router call ke liye system
  prompt truncation band/budget bada kiya, test assert karta hai ki
  bheje gaye prompt mein har description poori gayi.

Tests: `tests/test_registry_routing.py` (5) — prompt = registry
descriptions, categories prompt mein nahi; diverse requests
(greeting/capability/direct/research/gibberish) description-match se
route; follow-up video/review stored script reuse (research/script
dobara nahi); naya `poet` agent sirf register karke route+execute+
capability mein aaya, bina registration route nahi hua; video gate
(no script -> ask+pending, topic milte hi pending video complete).
Saari 11 suites pass. Imaandari: live LLM call nahi hua (key nahi);
mock supervisor prompt mein description phrase dhoondh kar agent
chunta hai — asli LLM ka description-match prompt par nirbhar hai,
pull karke khud test karna hoga.
