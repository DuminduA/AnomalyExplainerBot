import logging

from django.contrib.auth.decorators import login_required
from django.shortcuts import render
from rest_framework import status, viewsets
from rest_framework.decorators import action
from rest_framework.response import Response

from chat.gpt.setup_chat_client import GPTChat
from chat import conversations

logger = logging.getLogger(__name__)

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
            try:
                conversations.add_turn(request.user.id, anomaly_finder_id, conversation_history, user_message, response.content)
            except Exception:
                logger.exception("Saving the chat turn failed.")

            return Response({"bot_message": response.content})
        except ValueError as e:
            return Response({"bot_message": str(e)})

    @action(detail=False, methods=['delete'], name="clear-chat", url_path="clear-chat")
    def clear_history(self, request):
        request.session["chat_history"] = []
        try:
            conversations.clear(request.user.id, request.session.get("anomaly_finder_id"))
        except Exception:
            logger.exception("Clearing the saved conversation failed.")
        return Response({"success": True})

    @action(detail=False, methods=['get'], name="conversations", url_path="conversations")
    def list_conversations(self, request):
        return Response({"conversations": conversations.list_for_user(request.user.id)})

    @action(detail=False, methods=['post'], name="resume", url_path="resume")
    def resume(self, request):
        conversation = conversations.load(request.user.id, request.data.get("id"))
        if conversation is None:
            return Response({"message": "Conversation not found."}, status=status.HTTP_404_NOT_FOUND)
        # the resumed analysis becomes the active one, so Explain, BertViz and Captum work on it again
        request.session["anomaly_finder_id"] = conversation["anomaly_finder_id"]
        request.session["chat_history"] = conversation["messages"]
        return Response({k: conversation[k] for k in ("file_name", "display", "results")})