"""
Turns uploaded HDFS log lines into the (masked line, block summary) pairs that the
block-context model was trained on.

The rules below are copied from the training script
(notebooks/Restart/train_line_context.py, sections 1 and 2) and must stay identical to it.
Any difference changes the model input and lowers accuracy without an error.
"""
import re
from collections import Counter
from dataclasses import dataclass, field

# --- identical to train_line_context.py -------------------------------------------------------
HEADER = re.compile(r"^\d{6} \d{6} \d+ (\w+) ([^:]+): (.*)$")
BLK = re.compile(r"blk_-?\d+")


def mask(t):
    t = BLK.sub("BLK", t)
    t = re.sub(r"\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?", "IP", t)
    t = re.sub(r"\d{6,}", "N", t)          # sizes, job / task IDs and other long numbers
    return t


def message_text(raw):
    """Compact message of one raw log line: the header is dropped, non-INFO levels are kept as a prefix."""
    raw = raw.strip()
    m = HEADER.match(raw)
    text = (m.group(3) if m.group(1) == "INFO" else f"{m.group(1)}: {m.group(3)}") if m else raw
    return mask(text)


def block_summary(block_msgs):
    """Each distinct masked message of a block once, with its count, sorted alphabetically (KEEP_ORDER=False)."""
    counts = sorted(Counter(block_msgs).items())
    return " ; ".join(f"{c}x {m}" for m, c in counts)
# ----------------------------------------------------------------------------------------------

NO_BLOCK_ID = "no block ID"


@dataclass
class Block:
    block_id: str
    line_indices: list = field(default_factory=list)   # positions in the upload, in upload order
    messages: list = field(default_factory=list)       # masked message of each of those lines

    @property
    def summary(self):
        return block_summary(self.messages)


@dataclass
class ParsedUpload:
    lines: list                 # raw lines (empty lines removed), in upload order
    masked: list                # masked message per line
    blocks: dict                # block_id -> Block, in order of first appearance
    unclassified: dict          # line index -> reason (e.g. no block ID)


def parse_upload(raw_lines):
    """Group the uploaded lines by block. A line that names several blocks belongs to each of them,
    as in training. Lines without a block ID are kept but marked as not classifiable."""
    lines = [l.strip() for l in raw_lines if l and l.strip()]
    masked = [message_text(l) for l in lines]
    blocks, unclassified = {}, {}
    for i, (raw, msg) in enumerate(zip(lines, masked)):
        ids = list(dict.fromkeys(BLK.findall(raw)))      # unique, in order of appearance
        if not ids:
            unclassified[i] = NO_BLOCK_ID
            continue
        for b in ids:
            blk = blocks.setdefault(b, Block(b))
            blk.line_indices.append(i)
            blk.messages.append(msg)
    return ParsedUpload(lines=lines, masked=masked, blocks=blocks, unclassified=unclassified)
