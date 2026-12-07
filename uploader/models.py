from datetime import datetime

from mongoengine import Document, StringField, ListField, DateTimeField, IntField, FloatField


class UploadLog(Document):
    file_name = StringField()
    logs = ListField(StringField())
    predicted_class = ListField(IntField())   # 1 anomaly, 0 normal, -1 not classified
    masked = ListField(StringField())
    block_ids = ListField(StringField())      # first block ID of each line, '' if none
    probabilities = ListField(FloatField())   # -1.0 where not classified
    status = ListField(StringField())         # 'Anomaly', 'Normal' or 'Not classified (no block ID)'
    threshold = FloatField()
    model_repo = StringField()
    date = DateTimeField(default=datetime.now)
    anomaly_finder_id = StringField()

