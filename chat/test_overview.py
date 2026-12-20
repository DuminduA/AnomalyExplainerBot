import unittest

from chat.overview import build_overview


def pair(block, pred, prob):
    return {"block_number": block, "pred": pred, "prob": prob}


class BuildOverviewTests(unittest.TestCase):
    def test_build_overview_counts_block_as_anomalous_when_one_of_its_messages_is_anomalous(self):
        pairs = [pair(1, 0, 0.01), pair(1, 1, 0.97), pair(2, 0, 0.02)]

        text = build_overview(pairs, n_lines=5)

        self.assertEqual(text, "Upload overview: 5 lines, 2 blocks, 1 anomalous, 1 normal.\n"
                               "Block 1: anomalous (highest probability of Anomaly 0.97)\n"
                               "Block 2: normal (highest probability of Anomaly 0.02)")

    def test_build_overview_lists_blocks_in_number_order(self):
        pairs = [pair(3, 1, 1.0), pair(1, 0, 0.0), pair(2, 1, 0.9)]

        text = build_overview(pairs)

        self.assertEqual(text.splitlines()[1:], ["Block 1: normal (highest probability of Anomaly 0.00)",
                                                 "Block 2: anomalous (highest probability of Anomaly 0.90)",
                                                 "Block 3: anomalous (highest probability of Anomaly 1.00)"])

    def test_build_overview_mentions_lines_without_block_id_when_present(self):
        text = build_overview([pair(1, 1, 1.0)], n_lines=4, n_not_classified=2)

        self.assertEqual(text.splitlines()[0],
                         "Upload overview: 4 lines, 1 block, 1 anomalous, 0 normal, 2 lines not classified (no block ID).")

    def test_build_overview_accepts_objects_with_attributes(self):
        class P:
            def __init__(self, block_number, pred, prob):
                self.block_number, self.pred, self.prob = block_number, pred, prob

        text = build_overview([P(1, 1, 0.8)])

        self.assertEqual(text, "Upload overview: 1 block, 1 anomalous, 0 normal.\n"
                               "Block 1: anomalous (highest probability of Anomaly 0.80)")


if __name__ == "__main__":
    unittest.main()
