# Homework 3 · Factory Scale Challenge

200 personalized illustrations on Nebius Serverless Spot Jobs (H100, `--preemptible --follows-spot-price`, 1 h timeout), with the lesson 3.1 worker (`--step text --step illustration`), one deliberate interruption and a resume.

**Idea** (from my Homework 1, "Abidjan s'éveille"): each child from the 200-order CSV happily using their gift on a sunny morning in Abidjan, as a watercolor storybook illustration, with no text or logos. `wish`, `greeting` and `prompt` are filled for every row and checked with `load_kids` ([orders.csv](orders.csv)).

![First 20 orders](contact-sheet.png)

## Answers

| Question | Answer |
|---|---|
| Q1 · Minutes from the first Job submission to the end of the run | **58.9** |
| Q2 · Highest number of Spot Jobs running at the same time | **2** |
| Q3 · Estimated cost, including recovery and reviews (USD) | **0.90** ($0.8794 GPU + $0.0167 judge) |
| Q4 · Previously saved pictures drawn again by the replacement Job | **0** |

## What happened

* **Limits chosen before launch:** budget $5, deadline 120 min, minimum judge pass rate 40% (lesson 3.3 measured 12/25 = 48%). At most 2 Jobs at once, the preemptible quota of a new account.
* **Groups:** 8 groups of 25 (`g1`…`g8`), two at a time.
* **Interruption:** `g1` was cancelled once 5 pictures were in the bucket. It kept drawing while the cancel went through and stopped with **14 complete PNGs** (`k01`–`k14`), fingerprinted in [before-resume.json](before-resume.json).
* **Resume:** `g1-resume` got only the **11 missing IDs** (`k15`–`k25`). The IDs it actually drew, read from its illustration timings in `metrics_batch.json`, are exactly those 11, so **0 redraws**, and the 14 original pictures kept the same SHA-256 fingerprints after recovery.
* **Result:** 200/200 orders with a complete PNG, 9 Jobs in total ([summary.json](summary.json)).
* **Cost:** create-to-finish time of every Job, including the interrupted one, at $0.85 per Spot H100 hour (the lesson 3.3–3.4 rate), plus Gemma 3 27B review tokens at $0.10 / $0.30 per million.
* **Judge:** every picture reviewed with `review_picture` against my brief ("a child using this gift", no lettering or logos): **31 PASS / 200 (15.5%)**, below my 40% floor. Most RETRYs say the child holds the gift without clearly using it, or flag a small painter's signature in a corner ([reviews.json](reviews.json)).
* **What went wrong:** the first judge calls failed with `400 Conversation roles must alternate user/assistant`. Gemma 3 on Token Factory rejects the system message that the installed pydantic-ai adds for instructions. So the pass-rate floor could not stop the run while it was drawing. I moved the same instructions into the user message (`UserOnlyJudge` in [hw3_run.py](hw3_run.py)) and reviewed all 200 pictures after the drawing. The elapsed time includes that wait.

## Files

* [hw3_run.py](hw3_run.py): the orchestrator (orders, groups, interruption, resume, reviews, summary), built on `batch_jobs.py`, `spot_resume.py`, `batch_costs.review_picture` and `module2` from the course.
* [lancer3.sh](lancer3.sh): runs it from the course repository on my Mac.
