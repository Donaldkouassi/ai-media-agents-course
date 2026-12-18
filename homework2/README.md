# Homework 2 · Media Agent

| Notebook | Questions | Run |
|---|---|---|
| [devoir2_q1-q3_gpu_nebius.ipynb](devoir2_q1-q3_gpu_nebius.ipynb) | Q1–Q3 | Notebook 2.3 on real Nebius GPUs (H100 spot), from my Mac, with Leo's idea |
| [devoir2_agent_media.ipynb](devoir2_agent_media.ipynb) | Q4–Q6, learning in public | Judge notebook 2.4 on Colab (Token Factory), plus my judge on my Homework 1 images |

## Answers

| Question | Answer | From |
|---|---|---|
| Q1 · Tool calls with an Endpoint | 3 (`start_endpoint` → `generate_image` → `stop_endpoint`) | real run |
| Q2 · Images from a Job | 4 (the 6-prompt call is refused with `ModelRetry`, then one Job makes 4) | real run |
| Q3 · Cost per image with a Job | $0.03 (Job ran 213 s → $0.122 for 4 images → $0.031 per image) | real run |
| Q4 · Judging with a shorter brief | 2 | Colab |
| Q5 · Judge consistency | 15 | Colab |
| Q6 · Reviews with one batch | 2 (no clip made) | Colab |

The Q1–Q3 section at the end of `devoir2_agent_media.ipynb` was a first pass with simulated GPU tools, before I had AI Cloud credits; the real run in `devoir2_q1-q3_gpu_nebius.ipynb` gives the same answers.

Everything was cleaned up after the run: no Endpoint left, and the Job ended `COMPLETED`.
