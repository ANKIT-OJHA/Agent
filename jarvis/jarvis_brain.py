"""
JARVIS Brain v1 - Smarter Brain + Memory
Made for Ankit - learning Python step by step.

What this does:
1. SHORT-TERM MEMORY: remembers what you said in this chat
2. LONG-TERM MEMORY: remembers facts about you in memory.json, even after you close it
3. REASONING: breaks a request into steps before answering

Run it:  python3 jarvis_brain.py
No internet, no API key, no extra install needed.
"""

import json
import os
from datetime import datetime

MEMORY_FILE = "memory.json"

# --- 1. LONG-TERM MEMORY: load and save ---

def load_memory():
    """Load facts from memory.json. If file is missing, start fresh."""
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "user": {"name": "Ankit"},
        "facts": [],
        "preferences": []
    }

def save_memory(memory):
    """Save facts to memory.json so JARVIS never forgets."""
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(memory, f, indent=2, ensure_ascii=False)

# --- 2. THE BRAIN: think in steps, then answer ---

def think_in_steps(user_text, memory):
    """
    This is the 'smarter brain' part.
    Real JARVIS does this: Understand -> Plan -> Remember -> Answer.
    We show the steps so you can see how it thinks.
    """
    text = user_text.lower().strip()

    # Step 1: Understand - what type of question is this?
    if "remember that" in text:
        return "LEARN", user_text
    if "what do you know" in text or "what do you remember" in text:
        return "RECALL", user_text
    if "who am i" in text or "my name" in text:
        return "RECALL_NAME", user_text
    if "time" in text:
        return "TIME", user_text
    if "plan my day" in text or "plan my" in text:
        return "PLAN", user_text
    if "hello" in text or "hi" in text or "hey jarvis" in text:
        return "GREET", user_text

    return "CHAT", user_text

def answer(intent, user_text, memory, chat_history):
    """Give the answer based on the intent found above."""

    if intent == "LEARN":
        # Example: "remember that I like cricket"
        fact = user_text.lower().replace("remember that", "").strip()
        # Keep original capitalisation for display
        fact = user_text[len("remember that"):].strip() if "remember that" in user_text.lower() else fact
        if fact:
            memory["facts"].append(fact)
            save_memory(memory)
            return f"Got it, {memory['user'].get('name', 'Boss')}. I will remember: {fact}"
        return "What should I remember? Tell me like this: remember that I like cricket"

    if intent == "RECALL":
        if not memory["facts"]:
            return "I don't know much about you yet. Teach me with: remember that ..."
        facts_text = "\n- ".join(memory["facts"])
        return f"Here is what I remember about you:\n- {facts_text}"

    if intent == "RECALL_NAME":
        name = memory["user"].get("name", "Boss")
        return f"You are {name}. You run Bhartiya Shringar in Noida and Delhi NCR, and you are building me, your JARVIS."

    if intent == "TIME":
        now = datetime.now().strftime("%I:%M %p, %d %B %Y")
        return f"It is {now}."

    if intent == "PLAN":
        # Reasoning demo: break a big task into small steps
        return (
            "Let me think in steps:\n"
            "Step 1: Check what is most important today\n"
            "Step 2: Do the hard work first in the morning\n"
            "Step 3: Keep 1 hour for learning Python / building JARVIS\n"
            "Step 4: Rest in the evening\n\n"
            "Tell me 3 things you want to do today, and I will make a real plan for you."
        )

    if intent == "GREET":
        name = memory["user"].get("name", "Boss")
        return f"Hello {name}. I am JARVIS, your smarter brain is online. I remember {len(memory['facts'])} things about you. What should we do?"

    # Default chat - uses short-term memory
    if chat_history:
        last = chat_history[-1]
        return f"I am still learning, but I remember you just said: '{last}'. Ask me to remember something, or say 'what do you know about me'."
    return "I heard you. I am still learning. Try: 'remember that I like chai' or 'what do you know about me'."

# --- 3. MAIN LOOP ---

def main():
    memory = load_memory()
    chat_history = []  # SHORT-TERM MEMORY - only for this run

    print("=" * 50)
    print("JARVIS Brain v1 - Smarter Brain + Memory")
    print("Type 'quit' to exit.")
    print("Try: remember that I like cricket")
    print("Try: what do you know about me")
    print("Try: plan my day")
    print("=" * 50)

    while True:
        user_text = input("\nYou: ").strip()
        if not user_text:
            continue
        if user_text.lower() in ["quit", "exit", "bye"]:
            save_memory(memory)
            print("\nJARVIS: Goodbye, Boss. I saved everything I learned.")
            break

        # Remember this chat in short-term memory
        chat_history.append(user_text)
        # Keep only last 5 chats in short-term memory
        chat_history = chat_history[-5:]

        intent, _ = think_in_steps(user_text, memory)
        reply = answer(intent, user_text, memory, chat_history)
        print(f"\nJARVIS: {reply}")

if __name__ == "__main__":
    main()
