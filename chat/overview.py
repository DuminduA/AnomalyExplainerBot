"""A short overview of the whole upload for the chat, so that questions such as "how many blocks are anomalous?"
can be answered. Only block numbers and counts are used, never block IDs, because this text is sent to OpenAI."""


def build_overview(pairs, n_lines=None, n_not_classified=None):
    """pairs: classified (block, message) pairs with block_number, pred (1 anomaly, 0 normal) and prob.
    A block is anomalous when at least one of its messages is classified as an anomaly."""
    blocks = {}
    for p in pairs:
        number = p["block_number"] if isinstance(p, dict) else p.block_number
        pred = p["pred"] if isinstance(p, dict) else p.pred
        prob = p["prob"] if isinstance(p, dict) else p.prob
        anomalous, best = blocks.get(number, (False, 0.0))
        blocks[number] = (anomalous or pred == 1, max(best, prob))

    numbers = sorted(blocks, key=lambda n: (n is None, n))
    n_anomalous = sum(1 for n in numbers if blocks[n][0])
    counts = [_plural(len(numbers), "block"), f"{n_anomalous} anomalous", f"{len(numbers) - n_anomalous} normal"]
    if n_lines is not None:
        counts.insert(0, _plural(n_lines, "line"))
    if n_not_classified:
        counts.append(_plural(n_not_classified, "line") + " not classified (no block ID)")
    rows = [f"Block {n if n is not None else '?'}: {'anomalous' if blocks[n][0] else 'normal'} "
            f"(highest probability of Anomaly {blocks[n][1]:.2f})" for n in numbers]
    return "Upload overview: " + ", ".join(counts) + ".\n" + "\n".join(rows)


def _plural(n, word):
    return f"{n} {word}" + ("" if n == 1 else "s")
