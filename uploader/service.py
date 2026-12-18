import logging

import numpy as np
from django.conf import settings

from anomaly_detecter_model.anomaly_detection_roberta_model import AnomalyDetectionRobertaModel
from anomaly_detecter_model.preprocessing import parse_upload, NO_BLOCK_ID, BLK
from chat.gpt.setup_log_analyzer_client import GPTAnomalyAnalyzer
from explainer.attention_report import build_attention_report, reduce_attention, clean_token
from uploader.models import UploadLog
from visualization.models import ModelAttentions

logger = logging.getLogger(__name__)


class UploadValidationError(ValueError):
    pass


class FileUploaderService:
    anomaly_detect_model_class = AnomalyDetectionRobertaModel()
    client = GPTAnomalyAnalyzer()

    def classify_upload(self, log_data, anomaly_finder):
        """
        Classify every line of the upload as a (masked line, block summary) pair.
        Each distinct message of a block is classified once and the result is shared by all
        lines of the block with that message. Lines without a block ID are not classified.
        """
        parsed = parse_upload(log_data)
        if not parsed.blocks:
            raise UploadValidationError("❌ No HDFS block IDs (blk_...) found. The model needs the lines of whole blocks.")
        if len(parsed.blocks) > settings.MAX_BLOCKS_PER_UPLOAD:
            raise UploadValidationError(
                f"❌ The file contains {len(parsed.blocks)} blocks. Please upload at most "
                f"{settings.MAX_BLOCKS_PER_UPLOAD} blocks at a time.")

        model = self.anomaly_detect_model_class
        n = len(parsed.lines)
        line_prob = [-1.0] * n
        block_results, pairs = [], []

        for number, block in enumerate(parsed.blocks.values(), start=1):
            summary = block.summary
            positions = {}
            for idx, msg in zip(block.line_indices, block.messages):
                positions.setdefault(msg, []).append(idx)

            block_probs = {}
            for msg, idxs in positions.items():
                result = model.classify_pair(msg, summary, with_attention=True)
                record = self._save_pair(anomaly_finder.uid, block.block_id, number, msg, summary, idxs, result)
                pairs.append({"id": str(record.id), "block_id": block.block_id, "log": msg,
                              "prob": round(result["prob"], 4), "pred": result["pred"], "n_lines": len(idxs)})
                block_probs[msg] = result["prob"]
                for i in idxs:
                    line_prob[i] = max(line_prob[i], result["prob"])   # a line in several blocks keeps its highest score

            flagged = [m for m, p in block_probs.items() if p >= model.threshold]
            block_results.append({
                "block_id": block.block_id,
                "block_number": number,
                "n_lines": len(block.line_indices),
                "summary": summary,
                "flagged_messages": flagged,
                "max_prob": max(block_probs.values()),
                "anomalous": bool(flagged),
            })

        status, predicted = [], []
        for i in range(n):
            if i in parsed.unclassified:
                status.append(f"Not classified ({NO_BLOCK_ID})")
                predicted.append(-1)
            else:
                pred = int(line_prob[i] >= model.threshold)
                status.append("Anomaly" if pred else "Normal")
                predicted.append(pred)

        return parsed, line_prob, predicted, status, block_results, pairs

    def _save_pair(self, anomaly_finder_id, block_id, block_number, msg, summary, line_indices, result):
        model = self.anomaly_detect_model_class
        input_ids = result["input_ids"]
        tokens = model.tokenizer.convert_ids_to_tokens(input_ids)
        segments = model.segments(input_ids)
        attentions = result["attentions"]

        report = build_attention_report(attentions, tokens, segments)
        kept, reduced = reduce_attention(attentions, segments, settings.ATTENTION_VIEW_CONTEXT_TOKENS)

        return ModelAttentions(
            anomaly_finder_id=anomaly_finder_id,
            block_id=block_id,
            block_number=block_number,
            log=msg,
            summary=summary,
            line_indices=line_indices,
            prob=result["prob"],
            pred=result["pred"],
            threshold=model.threshold,
            input_ids=input_ids,
            tokens=[clean_token(tokens[i]) for i in kept],
            segments=[segments[i] for i in kept],
            attn_shape=list(reduced.shape),
            attn_f16=reduced.astype(np.float16).tobytes(),
            attention_report=report,
        ).save()

    def explain_blocks(self, block_results, conversation_history, parsed):
        anomalous = [b for b in block_results if b["anomalous"]]
        explanations = self.client.get_gpt_response(anomalous) if anomalous else {}

        if explanations:
            numbers = {b["block_id"]: b["block_number"] for b in block_results}
            # block numbers, not block IDs: the history is sent to OpenAI with every chat message
            history_text = "\n\n-------------------\n\n".join(
                f"Block {numbers[bid]}:\n{text}" for bid, text in explanations.items())
        else:
            history_text = "No anomalies detected."
        # Only masked text is kept in the history, because the history is sent to OpenAI with every chat message
        # marked as context: these two entries are always sent, however long the conversation gets
        conversation_history.append({"role": "user", "content": "\n".join(parsed.masked), "context": True})
        conversation_history.append({"role": "bot", "content": history_text, "context": True})
        return conversation_history, explanations

    def save_logs(self, file, parsed, line_prob, predicted, status, anomaly_finder):
        block_ids = self._first_block_ids(parsed)
        UploadLog(
            file_name=file,
            logs=parsed.lines,
            masked=parsed.masked,
            block_ids=block_ids,
            probabilities=line_prob,
            predicted_class=predicted,
            status=status,
            threshold=self.anomaly_detect_model_class.threshold,
            model_repo=self.anomaly_detect_model_class.repository_id,
            anomaly_finder_id=anomaly_finder.uid,
        ).save()

    def process_file(self, conversation_history, file, log_data, anomaly_finder):
        parsed, line_prob, predicted, status, block_results, pairs = self.classify_upload(log_data, anomaly_finder)
        self.save_logs(file, parsed, line_prob, predicted, status, anomaly_finder)
        conversation_history, explanations = self.explain_blocks(block_results, conversation_history, parsed)

        pairs_by_block = {}
        for p in pairs:
            pairs_by_block.setdefault(p["block_id"], []).append(p)
        blocks = []
        for b in sorted(block_results, key=lambda b: (not b["anomalous"], -b["max_prob"])):
            blocks.append({
                "block_id": b["block_id"],
                "n_lines": b["n_lines"],
                "anomalous": b["anomalous"],
                "max_prob": round(b["max_prob"], 4),
                "explanation": explanations.get(b["block_id"], ""),
                "pairs": sorted(pairs_by_block.get(b["block_id"], []), key=lambda p: p["prob"], reverse=True),
            })

        anomalous_blocks = sum(b["anomalous"] for b in blocks)
        message = (f"Analysis done. {anomalous_blocks} of {len(blocks)} blocks are anomalous. "
                   f"Click Explain on a line to ask about it.") if anomalous_blocks else "Analysis done. No anomalies detected."
        not_classified = [{"index": i, "line": parsed.lines[i]} for i, p in enumerate(predicted) if p == -1]
        return {
            "message": message,
            "conversation_history": conversation_history,
            "summary": {
                "lines": len(parsed.lines),
                "blocks": len(blocks),
                "anomalous_blocks": anomalous_blocks,
                "anomaly_lines": sum(p == 1 for p in predicted),
                "normal_lines": sum(p == 0 for p in predicted),
                "not_classified": len(not_classified),
            },
            "blocks": blocks,
            "not_classified": not_classified,
        }

    @staticmethod
    def _first_block_ids(parsed):
        return [next(iter(BLK.findall(raw)), "") for raw in parsed.lines]
