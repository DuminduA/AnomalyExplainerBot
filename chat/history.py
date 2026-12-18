"""Helpers for the chat history kept in the session.

The history is a list of {"role": "user" | "bot", "content": str} entries. The two entries added
right after an upload (the masked log and the block reports) are marked with "context": True.
"""


def trim_history(history, max_turns):
    """Return the part of the history that is sent to the language model.

    The upload context is always kept, so every question still knows what was analysed.
    Of the other entries only the last ``max_turns`` question/answer pairs are kept, which
    stops the number of tokens per question from growing with the length of the conversation.
    ``max_turns`` of 0 or less keeps only the context.
    """
    context = [m for m in history if m.get("context")]
    turns = [m for m in history if not m.get("context")]
    keep = max(int(max_turns), 0) * 2
    recent = turns[-keep:] if keep else []
    return context + recent
