"""Saving and resuming conversations.

Each successful upload gets one ChatHistory document. It holds the analysis results, the history sent to
the language model and the messages shown in the chat window, so that the conversation can be reopened
after a page refresh, a logout or a closed browser.
"""
import json
from datetime import datetime

from bson import ObjectId

from chat.models import ChatHistory

MAX_LISTED = 20


def _plain(value):
    """mongoengine returns its own list and dict types; turn them into plain JSON values."""
    return json.loads(json.dumps(value, default=str))


def _current(user_id, anomaly_finder_id):
    if not anomaly_finder_id:
        return None
    return ChatHistory.objects(user=str(user_id), anomaly_finder_id=anomaly_finder_id).first()


def start(user_id, anomaly_finder_id, file_name, history, results):
    """Save a new conversation right after an upload was analysed."""
    return ChatHistory(
        user=str(user_id),
        anomaly_finder_id=anomaly_finder_id,
        file_name=file_name or "",
        messages=history,
        display=[{"sender": "bot", "text": results.get("message", "")}],
        results=results,
    ).save()


def add_turn(user_id, anomaly_finder_id, history, question, answer):
    """Store one question and answer of the current conversation. Returns None if there is no saved conversation."""
    conversation = _current(user_id, anomaly_finder_id)
    if conversation is None:
        return None
    conversation.messages = history
    conversation.display = list(conversation.display) + [
        {"sender": "user", "text": question},
        {"sender": "bot", "text": answer},
    ]
    conversation.updated = datetime.now()
    return conversation.save()


def clear(user_id, anomaly_finder_id):
    """Mirror the Clear history button: the messages go, the analysis results stay."""
    conversation = _current(user_id, anomaly_finder_id)
    if conversation is None:
        return None
    conversation.messages = []
    conversation.display = []
    conversation.updated = datetime.now()
    return conversation.save()


def list_for_user(user_id, limit=MAX_LISTED):
    """The user's saved conversations, newest first, as short summaries for the picker."""
    items = []
    for c in ChatHistory.objects(user=str(user_id), results__summary__exists=True).order_by("-date")[:limit]:
        summary = (c.results or {}).get("summary", {})
        items.append({
            "id": str(c.id),
            "file_name": c.file_name or "Upload",
            "date": c.date.isoformat(timespec="minutes") if c.date else "",
            "blocks": summary.get("blocks"),
            "anomalous_blocks": summary.get("anomalous_blocks"),
        })
    return items


def load(user_id, conversation_id):
    """A saved conversation of this user as plain data, or None if it does not exist or belongs to someone else."""
    if not conversation_id or not ObjectId.is_valid(str(conversation_id)):
        return None
    conversation = ChatHistory.objects(id=str(conversation_id), user=str(user_id)).first()
    if conversation is None or not conversation.results:
        return None
    return {
        "anomaly_finder_id": conversation.anomaly_finder_id,
        "file_name": conversation.file_name or "",
        "messages": _plain(conversation.messages),
        "display": _plain(conversation.display),
        "results": _plain(conversation.results),
    }
