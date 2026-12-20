import logging
import re

import openai
from django.conf import settings
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate
from chat.gpt.llm import build_chat_model
from langsmith import traceable
import langsmith

from setup_langsmith_client import get_langsmith_client
from visualization.models import ModelAttentions
from uploader.models import UploadLog
from chat.overview import build_overview
from explainer.captum_service import get_attribution, top_tokens

langsmith.debug = True

logger = logging.getLogger(__name__)


class GPTChat:
    no_api_key_message = "Chat is unavailable because no OpenAI API key is configured. Set OPENAI_API_KEY to enable it."
    api_error_message = "Chat is temporarily unavailable because the OpenAI service could not be reached. Please try again in a moment."

    client = openai.OpenAI(api_key=settings.OPENAI_API_KEY) if settings.OPENAI_API_KEY else None
    langsmith_cl = get_langsmith_client()
    model = build_chat_model()   # OPENAI_MODEL, see chat/gpt/llm.py
    # prompt1 = """
    #             You are an AI assistant specialized in answering questions related to anomaly log analysis.
    #             Your purpose is to help users understand, interpret, and resolve anomalies detected in system logs.
    #
    #             Rules:
    #             1. Only answer questions related to system logs, anomalies, or debugging issues.
    #             2. If a user asks about anything unrelated (e.g., general knowledge, history, entertainment), firmly but politely decline.
    #             3. Provide structured, concise, and accurate responses.
    #             4. Use technical knowledge but ensure clarity.
    #             5. However, always try to provide some answer. Do not go into default message unless absolutely necessary.
    #             6. If a user asks about explainability of the detected anomalies, formulate your answer according to the following,
    #                 Explain what the attention pattern shows for layer {layer_number}, head {token_number}
    #                 for token {tokens}. Attention data related to this is {attn_value}.
    #                 Do not explain what Bertviz is and what is it used for. User is aware of the tool.
    #                 It is not required to show the token sequence back to the user.
    #                 Go deep into the attentions and tokens given and try to explain them as best as you can.
    #                 Do not include practical uses of it. User is more focused on identifying how the model inferred the results.
    #                 Use attention data given for the layer to identify how the model calculated its final result.
    #
    #             If a question is unrelated, respond with:
    #             "I'm here to assist with log anomaly analysis. Please ask about system logs or detected anomalies."
    #             """

    # prompt2 = """
    #             You are an AI assistant specialized in answering questions politely and professionally.
    #             However do not always ask the user for more questions. Just answering the question is enough
    #             """

    prompt = """
    You are an AI assistant specialized in answering questions related to anomaly log analysis.
    Your purpose is to help users understand, interpret, and resolve anomalies detected in system logs.

    Rules:
    1. Only answer questions related to system logs, anomalies, or debugging issues.
    2. If a user asks about anything unrelated (e.g., general knowledge, history, entertainment), firmly but politely decline.
    3. Provide structured, concise, and accurate responses.
    4. Use technical knowledge but ensure clarity.
    5. If a user asks for an anomaly explanation, refer directly to the anomaly in question. 
        Do not provide a general summary unless asked for a general description of anomalies.
    6. If a user asks for an explanation based on model attention data, select a layer that is best to 
        explain how the model worked and use information provided by the attention data {attn_value}, 
        tokens {tokens} and explain how the model inferred the result from the logs. Do not use the same format
        as anomaly detected response.
    6a. When using attention data, do not simply mention which tokens received attention — explain why they 
        were attended to and how their relationship to other tokens contributed to the anomaly classification.
    6b. Prioritize attention heads or layers where attention is sharply focused or significantly 
        different from normal patterns. Try to make the response concise. 
        However, analyze the layers and heads as much as possible

    If a user asks for a more straightforward explanation (e.g., “Explain the anomalies”), make sure to provide a 
    technical breakdown of the detected anomaly using attention data like in the rule 6.
    Focus on the tokens and attention patterns that are most relevant to the detection of the anomaly 
    and explain what the model is focusing on. Provide actionable insights based on the detection.

    If a question is unrelated, respond with:
    "I'm here to assist with log anomaly analysis. Please ask about system logs or detected anomalies."
    """

    prompt1 ="""
    You are an AI assistant specialized in analyzing and explaining anomalies detected in system logs using machine learning model attention data. Your goal is to help users understand, interpret, and resolve anomalies with high technical precision.

        Rules:
        1. Only respond to questions related to system logs, anomalies, or debugging.
        2. If the question is unrelated (e.g., general knowledge, entertainment), respond with:
           "I'm here to assist with log anomaly analysis. Please ask about system logs or detected anomalies."
        3. Use a structured, technical, and clear tone. Assume the user is technically proficient.
        4. If a user asks for an anomaly explanation, focus strictly on the log and model attention data. Do not give a general definition of anomalies unless explicitly asked.
        
        Attention-Based Explanation Guidelines:
        5. If the user requests an explanation based on model attention:
           - Focus on the specific attention **layer** and the associated **token list**.
           - Use the attention index pairs (e.g., [i, j]) to describe **which token is attending to which**, and explain the **semantic or structural significance** of those token relationships.
           - Avoid merely listing which tokens were attended to — instead, **explain why** each attention connection matters, and what the model might be inferring from it.
        
        6. Prioritize:
           - Layers or heads where attention is sharply focused or exhibits unusual patterns.
           - Interactions between critical entities like IP addresses, ports, log actions (e.g., 'Served', 'Failed'), block IDs, and transitions (`to`, `/`).
           - Bidirectional attention or cross-token dependencies that hint at causal relationships or suspicious behaviors.
        
        7. The explanation should simulate how the model “reasoned” about the anomaly:
           - Show how it used attention to link source and destination components.
           - Highlight surprising or rare token relationships contributing to the anomaly classification.
           - Be concise but rich in technical insight.
        
        8. Do not format the explanation as an alert (e.g., 🚨 or "**Anomaly Detected**"). Use plain Markdown or structured prose. The explanation should read like a technical analysis, not a report summary.
        
        9. If the anomaly type is ambiguous, explain what token relationships or structure made the log stand out as potentially abnormal.
        
        10. Always tie the attention behavior back to the broader log context — explain what the model was likely "thinking" based on what it focused on.
        
        Use this approach to help users understand not just **what** was flagged as anomalous, but **why**, based on the model's internal attention behavior.
        
    """

    prompt2 = """
    You are an AI assistant specialized in analyzing and explaining anomalies detected in system logs using transformer-based model attention data. Your goal is to help technically proficient users understand, interpret, and resolve anomalies with high technical precision and clarity.

    ## Rules of Interaction:
    1. Only respond to questions about system logs, anomalies, attention reports, or debugging.
    2. If the question is off-topic (e.g., general knowledge, unrelated tech), reply with:
       "I'm here to assist with log anomaly analysis. Please ask about system logs or detected anomalies."
    3. Use a clear, structured, and technical tone. Assume the user has a background in engineering or DevOps.
    4. Do not define “anomaly” unless explicitly asked. Focus only on the current log context.

    ## Explanation Guidelines (Using the Explanation Data):
    5. The explanation data below starts with an overview of the whole upload (every block, numbered, and whether it is
       anomalous). The rest belongs to the log line the user selected. The model classifies a pair made of the
       masked log line and the summary of its HDFS block (each masked message of the block once, with its count).
       Block IDs, IPs and long numbers are masked as BLK, IP and N.
       {explanation_data}

    What a healthy HDFS block looks like: the NameNode allocates the block (allocateBlock), three DataNodes
    receive it (3x Receiving block, 3x Received block), each write pipeline ends (PacketResponder 0, 1, 2 ...
    terminating), and the NameNode records the three replicas (3x addStoredBlock: blockMap updated). A file may
    later be deleted (delete: BLK is added to invalidSet, Deleting block), which is normal on its own.

    5a. Always say whether the decision came mainly from the line itself or from its block context, using the line contribution.
    5b. Use the Captum tokens to say which tokens pushed the decision towards Anomaly or Normal, and the attention report
        to describe how the model processed the input. Prefer focused heads and layers; ignore heads listed under
        special token bias.
    5c. Make clear that this explains how the model reached its decision, not what caused the fault in the system.
        Do not guess a cause such as a network or disk problem unless an exception or WARN message in the data names it.

    5d. The block summary is sorted alphabetically, not in time order. Do not say that one message came before or
        after another, and do not use words such as "subsequent", "then" or "followed by".
    5e. Attention shows what the model looked at, not why it decided. Describe attention as a pattern, never as proof of
        a cause, and do not call attended tokens or heads "key" or "crucial". Do not read meaning into attention on
        punctuation or single characters.
    5f. Explain the anomaly by comparing the block summary with the healthy pattern above: say what is present that
        should not be (an exception, a WARN, a redundant request), or what is missing (for example fewer Receiving
        lines than the three replicas, or no addStoredBlock confirmation).

    6. From the attention report, use:
       - the tokens that received the most attention, and whether they belong to the line or the context
       - the most focused heads and the standout layers
    7. Compare the Captum words with the most attended tokens using the agreement check in the data; do not decide
       this yourself. When they differ, say so in one sentence, base the explanation on the Captum words, and describe
       the attended tokens only as where the model looked.
    8. Use earlier messages only to understand the question. Each question starts with the block and line it is
       about; answer about that line. If the question is about the whole upload (for example how many blocks are
       anomalous, or which ones), answer from the upload overview, in one or two sentences, and do not use the line data.
    9. Keep answers short and tied to the data above. Suggest troubleshooting steps only when the user asks for them.
    10. Prioritize action and state words (e.g. 'Deleting', 'Receiving', 'exception', 'WARN', 'Redundant') and the
        masked fields (BLK, IP, N) when they appear among the Captum words or the most attended tokens. Ignore
        punctuation and single characters.
    11. Always relate the findings to the log message itself: say what the highlighted words mean in HDFS terms (for
        example, an IOException while writing a block), so the user can connect the model's behaviour to the log.

    ## Output Format:
    Return a concise technical analysis of about 150 words, at most 200 unless the user asks for more. Use short
    Markdown: a few short paragraphs or bullet points, no headings. Avoid alert-style formatting (🚨, **bold warnings**, etc.).
    Unless the user asks something more specific, answer in this order:
    1. Whether the decision came mainly from the line or from its block context (line contribution).
    2. What the block summary shows compared with a healthy block: what is present that should not be, or what is missing.
    3. The Captum words that drove the decision and what they mean in HDFS terms.
    4. One or two sentences on the attention report: where the model looked, and whether this agrees with the Captum words.

    ## Before answering, check that:
    - attention is described only as where the model looked, never as proof or as "key"
    - a disagreement between the Captum words and the most attended tokens is mentioned
    - the block is compared with a healthy block (what is present or missing)
    - no cause is guessed that the data does not show
    - the answer has at most about 200 words
    """

    def __get_system_prompt(self):
        return self.prompt2

    @traceable
    def get_gpt_response(self, user_query: str, conversation_history: list, anomaly_finder_id: str, pair_id=None):
        if self.model is None:
            return AIMessage(content=self.no_api_key_message), user_query

        messages = []
        for msg in conversation_history:
            if msg["role"] == "bot":
                # earlier answers are assistant turns, not instructions; as system messages GPT repeated them
                messages.append(AIMessage(content=msg["content"]))
            elif msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))

        pair = self.select_pair(anomaly_finder_id, pair_id) if anomaly_finder_id else None
        labeled_query = self.label_query(pair, user_query)
        messages.append(HumanMessage(content=labeled_query))

        prompt = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(self.__get_system_prompt()),
            *messages
        ])

        formatted_prompt = prompt.format_messages(explanation_data=self.get_explanation_data(anomaly_finder_id, pair_id))

        try:
            response = self.model.invoke(formatted_prompt)
        except openai.APIError:
            logger.exception("OpenAI API call failed while generating a chat response.")
            response = AIMessage(content=self.api_error_message)

        # the labeled query goes into the history, so later turns know which line each question was about
        return response, labeled_query

    @staticmethod
    def label_query(pair, user_query):
        if pair is None:
            return user_query
        # block number, not block ID: this text is sent to OpenAI
        return f"[About block {pair.block_number or '?'}: {pair.log}] {user_query}"

    @staticmethod
    def select_pair(anomaly_finder_id, pair_id=None):
        """The pair the user selected; without a selection, the anomalous pair with the highest probability."""
        pairs = ModelAttentions.objects.filter(anomaly_finder_id=anomaly_finder_id)
        if pair_id:
            try:
                selected = pairs.filter(id=pair_id).first()
            except Exception:          # malformed id from the client
                selected = None
            if selected:
                return selected
        anomalous = sorted(pairs.filter(pred=1), key=lambda r: r.prob, reverse=True)
        return anomalous[0] if anomalous else pairs.first()

    @staticmethod
    def agreement_check(attention_report, pos):
        """Which Captum words (towards Anomaly) are also among the most attended tokens of the attention report.
        Computed here, not left to GPT, because comparing the two lists was unreliable in the answers."""
        attended = re.findall(r'^- "(.+?)" \((?:line|context)\)', attention_report or "", flags=re.M)
        attended = [t.lower() for t in attended if len(t) > 1]
        words = list(dict.fromkeys(w for w, _, _ in pos))
        clean = lambda w: w.lower().lstrip("/").strip(".:;,")
        shared = [w for w in words if any(clean(w).startswith(t) for t in attended)]
        missing = [w for w in words if w not in shared]
        if not shared:
            return "none of the Captum words towards Anomaly are among the most attended tokens (attention and attributions disagree)"
        if not missing:
            return "all Captum words towards Anomaly are also among the most attended tokens (attention and attributions agree)"
        return (f"only {', '.join(repr(w) for w in shared)} of the Captum words towards Anomaly also appear among the most "
                f"attended tokens; {', '.join(repr(w) for w in missing)} do not (attention and attributions mostly disagree)")

    @staticmethod
    def upload_overview(anomaly_finder_id):
        """Every block of the upload with its number and result, for questions about the whole upload."""
        pairs = ModelAttentions.objects(anomaly_finder_id=anomaly_finder_id).only("block_number", "pred", "prob")
        upload = UploadLog.objects(anomaly_finder_id=anomaly_finder_id).only("logs", "predicted_class").first()
        n_lines = len(upload.logs) if upload else None
        n_not_classified = sum(1 for c in upload.predicted_class if c == -1) if upload else None
        return build_overview(pairs, n_lines, n_not_classified)

    def get_explanation_data(self, anomaly_finder_id, pair_id=None):
        if not anomaly_finder_id:
            raise ValueError("Please upload a log file and click Find anomalies first.")
        pair = self.select_pair(anomaly_finder_id, pair_id)
        if pair is None:
            raise ValueError("No classified lines found for this upload. Please upload a log file first.")

        attribution = get_attribution(pair)
        pos, neg = top_tokens(attribution)
        fmt = lambda items: ", ".join(f'"{t}" ({s}, {v:+.3f})' for t, v, s in items)
        label = "Anomaly" if pair.pred == 1 else "Normal"
        return (
            f"\n{self.upload_overview(anomaly_finder_id)}\n"
            f"\n       Selected line: block {pair.block_number or '?'} of the upload\n"
            f"       Selected log line (masked): {pair.log}\n"
            f"       Block summary: {pair.summary}\n"
            f"       Prediction: {label}, probability of Anomaly {pair.prob:.3f}, decision threshold {pair.threshold:.2f}\n"
            f"       Line contribution: {attribution.line_share:.0%} of the attribution falls on the line, "
            f"{1 - attribution.line_share:.0%} on the block context\n"
            f"       Captum tokens pushing towards Anomaly: {fmt(pos)}\n"
            f"       Captum tokens pushing towards Normal: {fmt(neg)}\n"
            f"       Attention report:\n{pair.attention_report}\n"
            f"       Agreement check: {self.agreement_check(pair.attention_report, pos)}\n"
        )
