from datetime import datetime
from mongoengine import Document, StringField, DateTimeField, ListField, DictField


class ChatHistory(Document):
    """One saved conversation per analysed upload, so that it can be resumed later."""
    user = StringField()
    date = DateTimeField(default=datetime.now)
    anomaly_finder_id = StringField()
    file_name = StringField()
    messages = ListField(DictField())   # history sent to the language model (labelled questions, masked text)
    display = ListField(DictField())    # messages as shown in the chat window: {"sender": "user" | "bot", "text": ...}
    results = DictField()               # the analysis results as returned by the upload endpoint
    updated = DateTimeField(default=datetime.now)

    meta = {"indexes": ["user", "anomaly_finder_id"]}
