"""Homework 3 · Factory Scale Challenge (Donald Kouassi).

200 orders -> 8 groups of 25 on Spot H100 Jobs (the lesson 3.1 worker, --step text --step illustration).
Group g1 is interrupted after a few pictures, then a replacement Job draws only its missing orders.
Every saved picture is reviewed with review_picture against my own brief. One summary.json covers it all.

Run from the course repository, in 03-batch-media-generation-at-scale/code:
    uv run python hw3_run.py
Rerunning with the same RUN_ID reuses the Job receipts, the fingerprints and the reviews already saved.
"""

import asyncio
import csv
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "01-consistent-media-generation-on-serverless-gpus" / "code"))

from batch_costs import review_picture  # noqa: E402
from batch_inference import KidProfile, load_kids  # noqa: E402
from batch_jobs import TERMINAL, SpotBatch, contact_sheet, read_image, read_rows, write_shard  # noqa: E402
from module2 import INSTRUCTIONS, LLMPrice, Review, judge_model  # noqa: E402
from pydantic_ai import Agent, UnexpectedModelBehavior  # noqa: E402
from spot_resume import (  # noqa: E402
    cancel_and_wait,
    drawn_order_ids,
    finished_time,
    fingerprints,
    job_info,
    picture_keys,
    save_json,
)

# --- choices made before launch -----------------------------------------------------------------
RUN_ID = os.getenv("HW3_RUN_ID", "hw3-abidjan")
BUCKET = os.environ["BUCKET"]
GROUP_SIZE = 25  # 8 groups of 25
MAX_PARALLEL = 2  # a new account has 2 preemptible VMs per region
INTERRUPT_GROUP = "g1"
INTERRUPT_AFTER = 5  # cancel g1 once 5 pictures are in the bucket
SPOT_RATE = 0.85  # USD per H100 Spot hour, the rate used in lessons 3.3 and 3.4
JUDGE_PRICE = LLMPrice(input_per_m=0.10, output_per_m=0.30)  # Gemma 3 27B, as in 3.3 and 3.4
BUDGET_USD = 5.00  # stop launching new Jobs above this
DEADLINE_MIN = 120  # stop launching new Jobs after this
MIN_PASS_RATE = 0.40  # lesson 3.3 measured 12/25 = 48% with a stricter Christmas brief
REVIEW_CONCURRENCY = 2

LOCAL = HERE / "runs" / "hw3" / RUN_ID  # same folder for hw3_run.py and hw3_run_diag.py
LOCAL.mkdir(parents=True, exist_ok=True)
STATE = LOCAL / "state.json"


def log(*parts):
    print(datetime.now().strftime("%H:%M:%S"), *parts, flush=True)


class UserOnlyJudge:
    """live_judge() from module2, with the instructions moved into the user message.

    Gemma 3 on Token Factory rejects the system message that this pydantic-ai version adds for
    instructions ("Conversation roles must alternate user/assistant"). Same model, same
    instructions, same JSON schema through response_format, same Review output.
    """

    def __init__(self) -> None:
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "review", "schema": Review.model_json_schema()},
        }
        self.agent = Agent(
            judge_model(),
            output_type=str,
            model_settings={"temperature": 0, "extra_body": {"response_format": response_format}},
        )

    async def run(self, parts, usage=None):
        brief, image = parts
        prompt = f"{INSTRUCTIONS}\nAnswer with JSON: verdict (PASS or RETRY), problems (list), fix.\n\n{brief}"
        run = await self.agent.run([prompt, image], usage=usage)
        text = run.output.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            review = Review.model_validate_json(text)
        except ValueError as error:
            raise UnexpectedModelBehavior(f"unparseable review: {error}: {text[:200]}") from error

        class Result:
            output = review

        return Result()


def live_judge() -> UserOnlyJudge:
    return UserOnlyJudge()


# --- 1. the 200 orders --------------------------------------------------------------------------
def prepare_orders() -> Path:
    """Fill wish, greeting and prompt for each of the 200 orders, keeping each row's ID."""
    source = REPO / "examples" / "mediafactory" / "data" / "kids.csv"
    rows = read_rows(source)
    for row in rows:
        name, age, gift = row["name"], row["age"], row["wishlist"]
        row["wish"] = (
            f"Dear {name}, at {age} you wake up with Abidjan every morning. "
            f"Your wish for {gift} is on its way."
        )
        row["greeting"] = f"Bonjour {name} ! Abidjan s'éveille, et {gift} t'attend."
        row["prompt"] = (
            f"A warm watercolor children's storybook illustration: a cheerful {age}-year-old child "
            f"happily using {gift} on a sunny morning in Abidjan, Côte d'Ivoire, with colorful houses, "
            "palm trees, a lagoon in the distance and soft golden morning light. Vibrant West African "
            "colors, whimsical picture-book style, the child and the gift clearly visible. "
            "No text, no letters, no lettering, no signatures, no logos, no brand names."
        )
    path = LOCAL / "orders.csv"
    write_shard(path, rows)
    kids = load_kids(len(rows), path)  # validates every row with the worker's KidProfile
    assert len(kids) == 200 and all(isinstance(k, KidProfile) for k in kids)
    log(f"200 orders ready and validated with load_kids: {path}")
    return path


def brief_for(order: dict) -> str:
    return (
        f"Storybook scene: {order['prompt']}\n"
        f"Must show: a child using this gift: {order['wishlist']}.\n"
        "Must not show: lettering or logos."
    )


# --- state kept on disk so a rerun continues ----------------------------------------------------
def load_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"t0": None, "jobs": {}, "terminal": {}, "peak_running": 0, "interrupt": {}, "retries": {}}


def save_state(state: dict) -> None:
    STATE.write_text(json.dumps(state, indent=2))


async def main() -> None:
    orders_csv = prepare_orders()
    orders = read_rows(orders_csv)
    by_id = {o["id"]: o for o in orders}
    groups = {f"g{i + 1}": orders[i * GROUP_SIZE:(i + 1) * GROUP_SIZE] for i in range(8)}

    batch = SpotBatch(BUCKET, run_id=RUN_ID)
    batch.show_account()
    judge = live_judge()
    state = load_state()
    group_rows = {label: rows for label, rows in groups.items()}  # includes recovery groups later
    for label, ids in state["retries"].items():
        group_rows[label] = [by_id[i] for i in ids]
    for label, info in state["interrupt"].items():
        if "resume_ids" in info:
            group_rows[f"{label}-resume"] = [by_id[i] for i in info["resume_ids"]]

    reviews: dict[str, dict] = {}
    review_tasks: dict[str, asyncio.Task] = {}
    sem = asyncio.Semaphore(REVIEW_CONCURRENCY)

    async def review_group(label: str) -> None:
        job_id = state["jobs"][label]
        done_ids = set(fingerprints(batch, label))
        for order in group_rows[label]:
            if order["id"] not in done_ids:
                continue
            r = None
            for attempt in range(1, 4):
                try:
                    async with sem:
                        r = await review_picture(batch, label, job_id, order, judge, brief=brief_for(order))
                    break
                except Exception as error:  # keep the run going and show why the judge failed
                    log(f"review {order['id']} attempt {attempt} failed: {type(error).__name__}: {str(error)[:300]}")
                    if attempt == 1:
                        traceback.print_exc()
                    await asyncio.sleep(5 * attempt)
            if r is None:
                r = {"id": order["id"], "verdict": "ERROR", "tokens_in": 0, "tokens_out": 0}
            reviews[order["id"]] = {"group": label, **r}
        log(f"reviews done for {label}: {sum(1 for r in reviews.values() if r['group'] == label)} pictures")

    queue = [label for label in group_rows if label not in state["terminal"]]
    queue.sort(key=lambda label: (label != INTERRUPT_GROUP, label in groups))
    for label in state["terminal"]:  # a rerun: reviews are cached on disk, reload them
        review_tasks[label] = asyncio.create_task(review_group(label))

    def spent_usd() -> float:
        return gpu_cost(state, batch)[0] + judge_cost(reviews)[0]

    stop_reason = None
    while True:
        # Which Jobs are active right now?
        active = {}
        running = 0
        for label, job_id in state["jobs"].items():
            if label in state["terminal"]:
                continue
            st = job_info(job_id)["status"]["state"]
            if st in TERMINAL:
                state["terminal"][label] = {"state": st, "seen": datetime.now(timezone.utc).isoformat()}
                log(f"{label} {job_id} -> {st} ({sum(1 for _ in picture_keys(batch, label))} pictures)")
                save_state(state)
                handle_terminal(label, st, state, group_rows, batch)
                review_tasks[label] = asyncio.create_task(review_group(label))
                # Recovery groups added by handle_terminal go to the front of the queue.
                for extra in list(group_rows):
                    if extra not in state["jobs"] and extra not in queue and extra not in groups:
                        queue.insert(0, extra)
                continue
            active[label] = st
            running += st == "RUNNING"
        state["peak_running"] = max(state["peak_running"], running)

        # Interrupt g1 once enough pictures are in the bucket.
        if INTERRUPT_GROUP in active and "cancelled" not in state["interrupt"].get(INTERRUPT_GROUP, {}):
            count = sum(1 for _ in picture_keys(batch, INTERRUPT_GROUP))
            if count >= INTERRUPT_AFTER:
                job_id = state["jobs"][INTERRUPT_GROUP]
                log(f"{INTERRUPT_GROUP}: {count} pictures in the bucket -> cancelling {job_id}")
                final = cancel_and_wait(job_id, INTERRUPT_GROUP)
                state["interrupt"][INTERRUPT_GROUP] = {"cancelled": True, "state": final}
                save_state(state)
                continue

        # Launch new Jobs within the limits.
        elapsed_min = (time.time() - state["t0"]) / 60 if state["t0"] else 0.0
        while queue and len(active) < state.get("max_parallel", MAX_PARALLEL) and stop_reason is None:
            reviewed = [r for r in reviews.values() if r.get("verdict") in {"PASS", "RETRY", "UNPARSEABLE"}]
            passes = sum(r["verdict"] == "PASS" for r in reviewed)
            if spent_usd() > BUDGET_USD:
                stop_reason = f"budget of ${BUDGET_USD} reached"
            elif elapsed_min > DEADLINE_MIN:
                stop_reason = f"deadline of {DEADLINE_MIN} min reached"
            elif len(reviewed) >= 50 and passes / len(reviewed) < MIN_PASS_RATE:
                stop_reason = f"judge pass rate {passes}/{len(reviewed)} below {MIN_PASS_RATE:.0%}"
            if stop_reason:
                log("STOP:", stop_reason)
                break
            label = queue.pop(0)
            if label in state["jobs"]:  # a rerun: this Job is already submitted
                active[label] = "SUBMITTED"
                continue
            if state["t0"] is None:
                state["t0"] = time.time()
                state["t0_iso"] = datetime.now(timezone.utc).isoformat()
            try:
                job_id = batch.submit(label, group_rows[label])
            except RuntimeError as error:
                receipt = batch.folder / f"{label}-job.json"
                if receipt.exists() and "job_id" not in json.loads(receipt.read_text()):
                    receipt.unlink()
                queue.insert(0, label)
                if active:  # probably no free Spot slot or quota: wait for a running Job
                    log(f"{label} not submitted yet ({str(error)[:160]}), retrying when a Job ends")
                    state["max_parallel"] = max(1, len(active))
                    break
                raise
            state["jobs"][label] = job_id
            save_state(state)
            log(f"submitted {label} ({len(group_rows[label])} orders) -> {job_id}")
            active[label] = "SUBMITTED"

        pending_reviews = [t for t in review_tasks.values() if not t.done()]
        if not active and (not queue or stop_reason) and not pending_reviews:
            break
        await asyncio.sleep(15)

    for task in review_tasks.values():
        await task  # surfaces any review error

    t_end = time.time()
    report = build_summary(state, groups, group_rows, reviews, batch, stop_reason, t_end)
    save_json(batch, "summary.json", report)
    (LOCAL / "summary.json").write_text(json.dumps(report, indent=2))
    (LOCAL / "reviews.json").write_text(json.dumps(reviews, indent=2, ensure_ascii=False))
    save_sheet(batch, group_rows, state)
    print("\n" + json.dumps(report, indent=2))
    log("Q1 minutes =", report["actual_wall_min"], "| Q2 peak =", report["peak_parallel_jobs"],
        "| Q3 USD =", report["total_cost_usd"], "| Q4 redraws =", report["regenerated_count"])


def handle_terminal(label: str, st: str, state: dict, group_rows: dict, batch: SpotBatch) -> None:
    """After the interrupted Job stops, save its complete pictures and queue only the missing IDs.
    A group that ends without all its pictures (a real Spot interruption) gets one retry."""
    if label == INTERRUPT_GROUP and "resume_ids" not in state["interrupt"].get(label, {}):
        before = fingerprints(batch, label)
        save_json(batch, "before-resume.json", before)
        (LOCAL / "before-resume.json").write_text(json.dumps(before, indent=2))
        missing = [o["id"] for o in group_rows[label] if o["id"] not in before]
        info = state["interrupt"].setdefault(label, {})
        info.update(completed_before_interruption=sorted(before), resume_ids=missing)
        group_rows[f"{label}-resume"] = [o for o in group_rows[label] if o["id"] in missing]
        log(f"{label}: {len(before)} complete pictures saved, replacement gets {len(missing)} IDs")
        save_state(state)
        return
    if label == f"{INTERRUPT_GROUP}-resume" or label.endswith("-retry"):
        return
    done = set(fingerprints(batch, label))
    missing = [o["id"] for o in group_rows[label] if o["id"] not in done]
    if missing and f"{label}-retry" not in state["retries"]:
        state["retries"][f"{label}-retry"] = missing
        group_rows[f"{label}-retry"] = [o for o in group_rows[label] if o["id"] in missing]
        log(f"{label} ended {st} with {len(missing)} missing pictures -> one retry queued")
        save_state(state)


def gpu_cost(state: dict, batch: SpotBatch) -> tuple[float, list[dict]]:
    """Create-to-finish time of every Job at the Spot rate, like lesson 3.2."""
    total, rows = 0.0, []
    for label, job_id in state["jobs"].items():
        job = job_info(job_id)
        created = datetime.fromisoformat(job["metadata"]["created_at"])
        if job["status"]["state"] in TERMINAL:
            try:
                end = finished_time(batch, label, job)
            except ValueError:
                end = datetime.fromisoformat(state["terminal"][label]["seen"])
        else:
            end = datetime.now(timezone.utc)
        seconds = max(0.0, (end - created).total_seconds())
        usd = seconds / 3600 * SPOT_RATE
        total += usd
        rows.append({"label": label, "job_id": job_id, "state": job["status"]["state"],
                     "seconds": round(seconds, 1), "gpu_usd": round(usd, 4)})
    return total, rows


def judge_cost(reviews: dict) -> tuple[float, int, int]:
    tin = sum(r.get("tokens_in", 0) for r in reviews.values())
    tout = sum(r.get("tokens_out", 0) for r in reviews.values())
    return JUDGE_PRICE.cost(tin, tout), tin, tout


def build_summary(state, groups, group_rows, reviews, batch, stop_reason, t_end) -> dict:
    complete = {}
    for label in state["jobs"]:
        for child_id, fp in fingerprints(batch, label).items():
            complete.setdefault(child_id, fp)
    before = state["interrupt"].get(INTERRUPT_GROUP, {}).get("completed_before_interruption", [])
    resume_label = f"{INTERRUPT_GROUP}-resume"
    drawn = sorted(drawn_order_ids(batch, resume_label)) if resume_label in state["jobs"] else []
    redrawn = sorted(set(drawn) & set(before))
    saved_before = json.loads((LOCAL / "before-resume.json").read_text()) if before else {}
    after = fingerprints(batch, INTERRUPT_GROUP) if before else {}
    unchanged = all(after.get(i, {}).get("sha256") == saved_before[i]["sha256"] for i in saved_before)
    gpu_usd, job_rows = gpu_cost(state, batch)
    judge_usd, tin, tout = judge_cost(reviews)
    reviewed = [r for r in reviews.values() if r.get("verdict") in {"PASS", "RETRY", "UNPARSEABLE"}]
    accepted = sum(r["verdict"] == "PASS" for r in reviewed)
    outcome = (
        f"stopped early: {stop_reason}" if stop_reason
        else f"completed: {len(complete)}/200 orders with a complete PNG"
    )
    return {
        "records": 200,
        "completed_records": len(complete),
        "outcome": outcome,
        "job_ids": list(state["jobs"].values()),
        "peak_parallel_jobs": state["peak_running"],
        "actual_wall_min": round((t_end - state["t0"]) / 60, 1),
        "total_cost_usd": round(gpu_usd + judge_usd, 4),
        "accepted_illustrations": accepted,
        "reviewed_illustrations": len(reviewed),
        "completed_before_interruption": before,
        "generated_on_resume": drawn,
        "regenerated_count": len(redrawn),
        "details": {
            "groups": {label: [o["id"] for o in rows] for label, rows in group_rows.items()},
            "jobs": job_rows,
            "gpu_usd": round(gpu_usd, 4),
            "judge_usd": round(judge_usd, 6),
            "judge_tokens": {"in": tin, "out": tout},
            "spot_usd_per_hour": SPOT_RATE,
            "judge_usd_per_million": JUDGE_PRICE.model_dump(),
            "limits": {"budget_usd": BUDGET_USD, "deadline_min": DEADLINE_MIN,
                       "min_pass_rate": MIN_PASS_RATE},
            "pass_rate": round(accepted / len(reviewed), 3) if reviewed else None,
            "regenerated_ids": redrawn,
            "original_fingerprints_unchanged_after_resume": unchanged,
            "first_submission": state.get("t0_iso"),
            "run_id": RUN_ID,
            "bucket_prefix": batch.prefix,
        },
    }


def save_sheet(batch, group_rows, state) -> None:
    """A contact sheet of the first 40 orders, for the write-up."""
    records, images = [], {}
    for label in ["g1", "g1-resume", "g2"]:
        if label not in state["jobs"]:
            continue
        for order in group_rows[label]:
            img = read_image(batch.s3, batch.bucket, f"{batch.prefix}/{label}/cards/{order['id']}/illustration.png")
            if img is not None and order["id"] not in images:
                images[order["id"]] = img
                records.append(order)
    records.sort(key=lambda o: o["id"])
    if records:
        contact_sheet(records[:40], images).save(LOCAL / "contact-sheet.png")
        log("contact sheet:", LOCAL / "contact-sheet.png")


async def diag() -> None:
    """Review one saved picture and print the full error if the judge fails."""
    orders = read_rows(prepare_orders())
    batch = SpotBatch(BUCKET, run_id=RUN_ID)
    state = load_state()
    label = next(iter(state["terminal"]))
    order = next(o for o in orders if o["id"] in fingerprints(batch, label))
    try:
        r = await review_picture(batch, label, state["jobs"][label], order, live_judge(), brief=brief_for(order))
        print("DIAG OK", order["id"], r.get("verdict"), r.get("tokens_in"), r.get("tokens_out"))
    except Exception:
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(diag() if "--diag" in sys.argv else main())
