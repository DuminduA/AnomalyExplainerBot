import logging
import uuid
from rest_framework import viewsets, status
from rest_framework.decorators import action
from rest_framework.response import Response

from visualization.models import AnomalyFinderId
from uploader.service import FileUploaderService, UploadValidationError
from chat import conversations

logger = logging.getLogger(__name__)


class UploaderViewSet(viewsets.ViewSet):
    service = FileUploaderService()

    @action(detail=False, methods=['post'])
    def find_anomalies(self, request):
        log_data = request.data.get("log_data", [])
        log_data = [line for line in log_data if line and line.strip()]
        if not log_data:
            return Response({"message": "❌ No log data provided."}, status=status.HTTP_400_BAD_REQUEST)

        file = request.data.get("file", "")
        conversation_history = []   # a new analysis starts a new conversation (block numbers restart at 1)
        anomaly_finder = self.create_new_anomaly_finder(request.user.id, request.session.session_key)

        try:
            results_dict = self.service.process_file(conversation_history, file, log_data, anomaly_finder)
        except UploadValidationError as e:
            anomaly_finder.delete()
            return Response({"message": str(e)}, status=status.HTTP_400_BAD_REQUEST)

        request.session["anomaly_finder_id"] = anomaly_finder.uid
        request.session["chat_history"] = results_dict.get("conversation_history")
        results = {k: results_dict[k] for k in ("message", "summary", "blocks", "not_classified")}
        try:
            conversations.start(request.user.id, anomaly_finder.uid, file, results_dict.get("conversation_history"), results)
        except Exception:
            # saving is a convenience; the analysis is still returned if MongoDB refuses the document
            logger.exception("Saving the conversation failed.")
        return Response(results)

    def create_new_anomaly_finder(self, user_id, session_id):
        anomaly_finder = AnomalyFinderId(uid=str(uuid.uuid4()), user=str(user_id), session_id=session_id).save()
        return anomaly_finder

    def create_new_session(self, request):
        request.session.flush()
