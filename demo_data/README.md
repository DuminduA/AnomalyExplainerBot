# Demo input files (real HDFS_v1 data)

Built from LogHub HDFS_v1 (Xu et al. 2009). The lines are unmodified raw log lines, in their original
time order. **None of these 7 blocks is among the 20,000 blocks used for training or cross-validation**
(checked against line_predictions.csv), so the final models have never seen them.

| File | Use |
|---|---|
| `hdfs_demo.log` | 100 raw lines from 7 blocks (3 normal, 4 anomalous). For the updated app (line + block context). |
| `hdfs_demo.csv` | Same 100 lines in the uploader's CSV format (header `log`, one line per row). |
| `hdfs_demo_small.csv` | 6 lines = 2 complete anomalous blocks (A1, A2). Fits the current app's 10-line limit. |
| `hdfs_demo_answer_key.csv` | Official label, number of lines, what to look for, and the block summary of each block. |

## The 7 blocks

| Case | Block | Label | Lines | What to look for |
|---|---|---|---|---|
| N1 | blk_-2916232210990791340 | Normal | 13 | Healthy write: allocate, 3x Receiving, 3x Received, 3x PacketResponder terminating, 3x addStoredBlock |
| N2 | blk_-7824696965510803928 | Normal | 19 | Healthy write, then a normal delete. Delete alone is not an anomaly |
| N3 | blk_7885143286898084391 | Normal | 22 | Normal block that contains a WARN (Got exception while serving). WARN != anomaly |
| A1 | blk_5023638450367348379 | Anomaly | 2 | Only allocate + one Receiving; the write never completed |
| A2 | blk_691196591292394 | Anomaly | 4 | writeBlock ... java.io.IOException: Could not read from stream |
| A3 | blk_6097169674824377848 | Anomaly | 20 | Like N2, plus WARN Unexpected error trying to delete block, BlockInfo not found |
| A4 | blk_-8334777599860708954 | Anomaly | 20 | Like N2, plus WARN Redundant addStoredBlock request |

Good pairs for the XAI demo: **N2 vs A3/A4** (same messages, one extra WARN line makes the block anomalous),
**N3** (a WARN that is *not* an anomaly), and **A1** (anomaly visible only from what is missing).

The current uploader allows at most 10 lines per file, so only `hdfs_demo_small.csv` works until that limit
is raised in the app update.
