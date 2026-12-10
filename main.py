"""
main.py
-------
Terminal interface of the NLP Q&A chatbot.

Run:
    python main.py              normal mode
    python main.py --debug      also shows every NLP step for each question
    python main.py --threshold 0.5
"""

import argparse
import re

import config
from chatbot import QAChatbot, Response

BANNER = """
==============================================================
   NLP-BASED Q&A CHATBOT  (Retrieval + optional Groq LLM)
   Topics: AI | Machine Learning | Deep Learning | NLP |
           Python | Data Science
--------------------------------------------------------------
   Type your question.  Commands:
     /help   show help          /debug  show/hide NLP steps
     exit / quit / bye   leave the chatbot
==============================================================
"""

HELP = """Ask any question about AI, ML, Deep Learning, NLP, Python or Data Science.
Examples:
  What is machine learning?
  difference between stemming and lemmatization
  how does a CNN work
Commands: /help  /debug  exit | quit | bye"""


def is_exit_command(text: str) -> bool:
    """True for 'exit', 'quit', 'bye' ... (ignores case and punctuation)."""
    cleaned = re.sub(r"[^\w\s]", "", text).strip().lower()
    return cleaned in config.EXIT_COMMANDS


def print_debug(response: Response) -> None:
    """Show what every NLP step produced (great for the demo)."""
    p = response.processed
    if p is None:
        return
    print("   +-- NLP STEPS ------------------------------------------")
    print(f"   | 1. cleaned      : {p.cleaned}")
    print(f"   | 2. normalized   : {p.normalized}")
    print(f"   | 3. tokens       : {p.tokens}")
    print(f"   | 4. POS tags     : {[f'{t}/{pos}' for t, pos in p.pos_tags]}")
    print(f"   | 5. entities     : {p.entities}")
    print(f"   | 6. no stopwords : {p.filtered}")
    print(f"   | 7. lemmas       : {p.lemmas}")
    print(f"   | 8. stems        : {p.stems}")
    print(f"   | 9. features     : {p.features}")
    if p.corrections:
        print(f"   |    spelling fix : {p.corrections}")
    if response.top_matches:
        print("   | 10. top matches :")
        for question, score in response.top_matches:
            print(f"   |      {score:6.1%}  {question}")
    print("   +--------------------------------------------------------")


def print_response(response: Response, debug: bool, threshold: float) -> None:
    if response.processed and response.processed.corrections:
        fixes = ", ".join(f"{a} -> {b}" for a, b in response.processed.corrections.items())
        print(f"\n(Spelling corrected: {fixes})", end="")
    print(f"\nBot: {response.message}")
    if response.status == "answer":
        print(f"     [Similarity: {response.confidence:.1%} | Intent: {response.intent} "
              f"| Matched: \"{response.matched_question}\"]")
    elif response.status == "low_confidence":
        print(f"     [Similarity: {response.confidence:.1%} is below the threshold "
              f"{threshold:.0%} | Closest: \"{response.matched_question}\"]")
    if debug:
        print_debug(response)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NLP-based Q&A chatbot with dense retrieval and Groq generation"
    )
    parser.add_argument("--debug", action="store_true", help="show all NLP steps")
    parser.add_argument("--threshold", type=float, default=config.CONFIDENCE_THRESHOLD,
                        help="minimum retrieval similarity between 0 and 1")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="return the stored answer without calling Groq",
    )
    args = parser.parse_args()

    print("Loading NLP, embedding, and LLM components, please wait ...")
    bot = QAChatbot(
        threshold=args.threshold,
        verbose=True,
        use_llm=not args.retrieval_only,
    )
    debug = args.debug
    print(BANNER)

    while True:
        try:
            user_input = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Goodbye! Have a great day.")
            break

        if is_exit_command(user_input):
            print("\nBot: Goodbye! Have a great day.")
            break
        if user_input.strip().lower() == "/help":
            print("\n" + HELP + "\n")
            continue
        if user_input.strip().lower() == "/debug":
            debug = not debug
            print(f"\nDebug mode {'ON' if debug else 'OFF'}\n")
            continue

        response = bot.get_response(user_input)
        print_response(response, debug, bot.threshold)


if __name__ == "__main__":
    main()
