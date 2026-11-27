# JARVIS Brain v1 — Smarter Brain + Memory

This is your first working JARVIS. It already remembers you.

## How to run it

1. Open terminal / command prompt
2. Go to this folder
3. Run:
```
python3 jarvis_brain.py
```

Try these:
```
hello
what do you know about me
remember that I like cricket
what do you know about me
plan my day
quit
```

Close it and run it again. It will still remember "I like cricket" — that is long-term memory.

## What you just learned in Python

**1. Dictionary `memory = {"user": {...}, "facts": [...]}`**
A box to store information with a name. Like a real brain storing facts.

**2. List `chat_history = []`**
Short-term memory. It only keeps the last 5 things you said in this chat. When you close the program, this list is gone.

**3. File `memory.json`**
Long-term memory. `json.dump` saves it to a file. `json.load` reads it back next time. This is how JARVIS never forgets.

**4. Function `def think_in_steps()`**
The brain. First it understands the type of question, then it plans, then it answers. This is called reasoning.

**5. `if / elif`**
Decision making. If user says "remember that", learn. If user says "what do you know", recall.

**6. `while True` loop**
Keeps JARVIS alive and listening until you type `quit`.

## The 2 types of memory

| Type | Where it lives | How long |
| Short-term | `chat_history` list in RAM | Only this chat |
| Long-term | `memory.json` file | Forever, even after restart |

Real JARVIS needs both. Short-term to follow the conversation, long-term to know you.

## How to make it even smarter — Next Step

Right now the brain is rule-based. It only understands a few fixed sentences.

Next version, we replace the `answer()` function with a real LLM (like ChatGPT API):

1. Send the user question + all facts from `memory.json` to the LLM
2. LLM thinks and replies in natural language
3. Save any new fact the LLM finds back to `memory.json`

That one change will make it 10x smarter, because it will understand any sentence, not just the ones we coded.

You do NOT need an API key for v1. We will add that in v2 when you are ready.

## Files

- `jarvis_brain.py` — the brain + memory code
- `memory.json` — what JARVIS knows about Ankit
