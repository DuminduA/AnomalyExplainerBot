import logging

import openai
from django.conf import settings
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_openai import ChatOpenAI
from langsmith import traceable

from langsmith.wrappers import wrap_openai

logger = logging.getLogger(__name__)


@traceable
class GPTAnomalyAnalyzer:

    no_api_key_message = "Anomaly detected. No OpenAI API key is configured, so a detailed explanation is unavailable."
    api_error_message = "Anomaly detected, but the explanation could not be generated because the OpenAI service is currently unavailable."

    client = wrap_openai(openai.OpenAI(api_key=settings.OPENAI_API_KEY)) if settings.OPENAI_API_KEY else None
    model = ChatOpenAI(model=settings.OPENAI_MODEL, temperature=0, api_key=settings.OPENAI_API_KEY) if settings.OPENAI_API_KEY else None

    def __get_system_prompt(self):
        return """
                You are an intelligent log analysis assistant that helps users understand and resolve anomaly logs efficiently.
                You receive one HDFS block that a classifier marked as anomalous: the block summary (each masked message of the
                block once, with its count) and the messages the classifier flagged. Block IDs, IPs and long numbers are masked
                as BLK, IP and N.

                What a healthy HDFS block looks like: the NameNode allocates the block (allocateBlock), three DataNodes
                receive it (3x Receiving block, 3x Received block), each write pipeline ends (PacketResponder 0, 1, 2 ...
                terminating), and the NameNode records the three replicas (3x addStoredBlock: blockMap updated). A file may
                later be deleted (delete: BLK is added to invalidSet, Deleting block), which is normal on its own.
                An anomaly can therefore be something present (an exception, a WARN, a redundant request) or something
                missing (for example a block that is allocated and received but never confirmed). Compare the block with
                this pattern and say which of the two it is. The block summary is sorted alphabetically, not in time order,
                so do not say that one message came before or after another.

                Your responses should be structured, concise, and action-oriented.
                
                Instructions:
                1. Identify the anomaly and state its type.
                2. Provide context, including log source and severity.
                3. Summarize the issue in simple, human-readable language.
                4. Suggest a possible cause based on log patterns.
                5. Recommend an action to resolve the issue.
                6. Include the one to three most relevant messages from the data as the log snippet.
                7. Be concise and professional.
                8. Prioritize clarity and actionability. If the anomaly type is unclear, suggest general troubleshooting steps.
                
                Format:
                🚨 Anomaly Detected: 
                Log Source:
                Severity:
                Issue Summary:
                Possible Cause:
                Recommended Action:
                
                🔍 Log Snippet:
                """

    @staticmethod
    def format_block(block):
        flagged = "\n".join(f"- {m}" for m in block["flagged_messages"])
        return (f"Block summary ({block['n_lines']} lines):\n{block['summary']}\n\n"
                f"Messages flagged as anomalous (highest probability {block['max_prob']:.3f}):\n{flagged}")

    def get_gpt_response(self, blocks: list):
        """One explanation per anomalous block, as {block_id: text}. Only masked text is sent to OpenAI."""
        results = {}
        if self.model is None:
            for b in blocks:
                results[b['block_id']] = f"{self.no_api_key_message}\n\n🔍 Log Snippet:\n`{b['flagged_messages'][0]}`"
            return results

        prompt = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(self.__get_system_prompt()),
            HumanMessagePromptTemplate.from_template("Log Data: {log_data}")
        ])
        for b in blocks:
            formatted_prompt = prompt.format_messages(log_data=self.format_block(b))
            try:
                response = self.model.invoke(formatted_prompt)
            except openai.APIError:
                logger.exception("OpenAI API call failed while generating an anomaly explanation.")
                results[b['block_id']] = f"{self.api_error_message}\n\n🔍 Log Snippet:\n`{b['flagged_messages'][0]}`"
                continue
            results[b['block_id']] = response.content
        return results
