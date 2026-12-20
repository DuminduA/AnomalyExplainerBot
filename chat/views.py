from bson import ObjectId
from django.contrib.auth.decorators import login_required
from django.shortcuts import render
from rest_framework import status, viewsets
from rest_framework.decorators import action
from rest_framework.response import Response

from chat.gpt.setup_chat_client import GPTChat
from explainer.captum_service import warm_attribution
from visualization.models import ModelAttentions

@login_required
def home(request):
    # the page does not reload earlier results or messages, so a page load starts a clean session state
    request.session.pop('chat_history', None)
    request.session.pop('anomaly_finder_id', None)
    return render(request, 'home/home.html')


class ChatBotViewSet(viewsets.ViewSet):
    client = GPTChat()
    @action(detail=False, methods=['post'], name="chat-with-gpt", url_path="chat-with-gpt")
    def get_response(self, request):
        try:
            data = request.data
            if isinstance(data, dict):
                user_message, pair_id = data.get("message", ""), data.get("pair_id")
            else:
                user_message, pair_id = data, None
            conversation_history = request.session.get("chat_history", [])

            anomaly_finder_id = request.session.get("anomaly_finder_id")

            response, labeled_query = self.client.get_gpt_response(user_message, conversation_history, anomaly_finder_id, pair_id)

            conversation_history.append({"role": "user", "content": labeled_query})
            conversation_history.append({"role": "bot", "content": response.content})
            request.session['chat_history'] = conversation_history

            return Response({"bot_message": response.content})
        except ValueError as e:
            return Response({"bot_message": str(e)})

    @action(detail=False, methods=['post'], name="warm-attribution", url_path="warm-attribution")
    def warm_attribution(self, request):
        """Start the word attributions of the selected line in the background, so the first question is faster."""
        pair = self._session_pair(request, request.data.get("pair_id"))
        if pair is None:
            return Response({"status": "not found"}, status=status.HTTP_404_NOT_FOUND)
        if not request.session.session_key:
            request.session.save()
        return Response({"status": warm_attribution(request.session.session_key, pair)})

    @staticmethod
    def _session_pair(request, pair_id):
        """The pair with this id, only if it belongs to the analysis of this session."""
        anomaly_finder_id = request.session.get("anomaly_finder_id")
        if not anomaly_finder_id or not pair_id or not ObjectId.is_valid(str(pair_id)):
            return None
        return ModelAttentions.objects(id=str(pair_id), anomaly_finder_id=anomaly_finder_id).first()

    @action(detail=False, methods=['delete'], name="clear-chat", url_path="clear-chat")
    def clear_history(self, request):
        request.session["chat_history"] = []
        return Response({"success": True})