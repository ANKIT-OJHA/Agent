# Personal Deep Research Assistant — For Ankit, For Himself
### Not for Bhartiya Shringar. Not for business. For you.

Forget the old plan. This is fresh.

## Your goal in one line
You ask anything. It does DEEP research, not a surface Google answer.
It reads many sources, checks them against each other, and gives you a full report with sources.

## Surface vs Deep — The Difference

**Surface search (Google / normal chatbot):**
You: "Best electric scooter under 1 lakh?"
It: 1 search, gives 3 names, no proof. Done in 5 seconds.

**Deep research (what you want to build):**
You: "Best electric scooter under 1 lakh?"
It does this:
1. Breaks it into 8 questions: price, range, battery, service, reviews, resale, charging, offers
2. Searches 15-20 times with different words
3. Opens 10-15 real pages and reads them
4. Finds where sources agree and where they disagree
5. Makes a comparison table
6. Gives final recommendation + why + source links

That takes 2-5 minutes, but the answer is 10x better. That is Deep Research, like Perplexity Deep Research and OpenAI Deep Research.

## The Multi-Agent Team — 5 Agents

1. **Planner Agent**
   Takes your big question, breaks it into small sub-questions.
   Example: "Is AI going to take jobs?" -> jobs at risk, new jobs, India impact, timeline, skills to learn.

2. **Searcher Agent**
   Runs many searches, not just one. Different angles, different words.
   Uses Tavily / Serper / DuckDuckGo search API.

3. **Reader Agent**
   Opens the best pages, extracts only the useful facts, ignores ads and fluff.
   Saves: fact + source URL + date.

4. **Checker / Critic Agent**
   Checks: Do 2 sources agree? Is this source old? Is this a sponsored post?
   Removes weak facts, keeps strong facts.

5. **Writer Agent**
   Writes the final report in simple, clear language:
   Short answer first, then details, then comparison table, then sources.

Supervisor controls all 5. You only talk to the Supervisor.

## Learning Roadmap — 8 Phases, 12 to 16 Weeks, 1 Hour a Day

### Phase 0: Python Basics (Week 1-2)
You started this with JARVIS Brain v1.
Learn: variables, if-else, loops, functions, lists, dicts, JSON, classes, API calls with `requests`.

### Phase 1: LLM Basics (Week 3)
Learn: API key, prompt, system prompt, tokens, temperature.
Project: Ask LLM a question, get answer. Then ask it to make 5 sub-questions from your question. That is the Planner Agent, v1.

### Phase 2: Single Agent + Tools (Week 4-5)
Learn: Tool use, ReAct loop: Think -> Search -> Read -> Think again.
Tools: LangChain
Project: Give agent 2 tools: `search_web(query)` and `read_page(url)`. Now it can research, not just talk from memory.

### Phase 3: Multi-Agent System (Week 6-8) — CORE
Learn: LangGraph, Supervisor pattern, state, handoff.
Project: Build the 5 agents above.
Flow: You ask -> Planner makes plan -> Searcher + Reader work in parallel -> Checker verifies -> Writer writes report.

### Phase 4: Memory + RAG (Week 9)
Learn: Vector DB (ChromaDB), embeddings, saving past research.
Project: "Remember my last research on scooters" — it recalls it, and updates it with new prices. No need to research from zero again.

### Phase 5: Backend API (Week 10)
Learn: FastAPI
Project: `POST /research` with `{"question": "..."}` -> returns deep report as JSON. Now you can use it from phone, website, anywhere.

### Phase 6: Deployment (Week 11-12)
Learn: GitHub, Docker, Render / Railway
Project: Deploy it live. You get a link. You ask from your phone, it researches in the cloud and sends you the report.

### Phase 7: LLMOps (Week 13-14)
This is how you run it properly:
1. Prompt versioning in Git
2. Evals: 20 test questions — check if answers have sources, are correct, are not hallucinated
3. Monitoring: log every research, time taken, cost, errors — LangSmith
4. Cost control: cheap model for search, smart model for final writing
5. Guardrails: never invent a source link, always say "I could not verify this" when unsure
6. CI/CD: push to GitHub -> auto test -> auto deploy

### Phase 8: Capstone (Week 15-16)
Your personal Deep Research Assistant, live, with history and dashboard.
You can research anything: phones, bikes, jobs, AI news, health, finance, travel.
Portfolio + video demo.

## Tools You Need
Python, VS Code, GitHub, OpenAI / Gemini API key, Tavily Search API (free tier), LangGraph, FastAPI, Docker, Render.

Cost to learn: Rs 0-500/month to start.

## Example You Can Try With Me Right Now
Ask me anything deep, and I will show you what a deep report looks like. For example:
- "Best phone under Rs 30,000 in India right now, for camera and battery?"
- "Will AI take my job in next 5 years, and what should I learn?"

Say "start Phase 1" and we will build the Planner Agent first.
