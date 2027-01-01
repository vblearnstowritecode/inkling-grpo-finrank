"""Five on-policy batches of 20 questions. Center reward within each four-attempt group."""

import math
import sys
import time
from statistics import mean

import tinker

from actor import collect, renderer
from env_fin import JUDGE, MODEL, OUT, read, save

LR = 2e-5


def datum(t, adv):
    ids = t["prompt_ids"] + t["ids"]
    mask = [0.0] * (len(t["prompt_ids"]) - 1)
    assert len(t["ids"]) == len(t["logp"]) and len(ids) < 65536
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(ids[:-1]),
        loss_fn_inputs=dict(
            target_tokens=ids[1:],
            logprobs=mask + t["logp"],
            advantages=mask + [adv] * len(t["ids"]),
        ),
    )


def train_batch(tc, groups, step):
    batch = []
    nt = 0
    metrics = []
    active = 0
    tokens = 0

    def flush():
        if not batch:
            return
        m = tc.forward_backward(batch.copy(), loss_fn="ppo").result().metrics
        assert all(math.isfinite(x) for x in m.values())
        metrics.append(m)
        batch.clear()

    for g in groups.values():
        avg = mean(r["reward"] for r in g)
        if all(r["reward"] == avg for r in g):
            continue
        active += 1
        for r in g:
            adv = r["reward"] - avg
            if not adv:
                continue
            for t in r["turns"]:
                n = len(t["prompt_ids"]) + len(t["ids"]) - 1
                if nt + n > 28000 or len(batch) >= 12:
                    flush()
                    nt = 0
                batch.append(datum(t, adv))
                nt += n
                tokens += len(t["ids"])
    flush()
    m = {}
    if active:
        save(OUT / f"update{step}.pending", dict(step=step, time=time.time()))
        m = tc.optim_step(tinker.AdamParams(learning_rate=LR)).result().metrics
        assert all(math.isfinite(x) for x in m.values())
    result = dict(
        active=active,
        step=step,
        optimizer=m,
        microbatches=len(metrics),
        generated=tokens,
        mean_reward=mean(r["reward"] for g in groups.values() for r in g),
    )
    save(OUT / f"update{step}.json", result)
    print(
        "STEP",
        step,
        active,
        "groups",
        tokens,
        "generated tokens, reward",
        result["mean_reward"],
        flush=True,
    )
    return result


def main(mode):
    assert MODEL == "thinkingmachines/Inkling-2-Mini:peft:65536:free"
    assert len(list((OUT / "before").glob("*-grade.json"))) == 30
    assert mode in ["train", "after"]
    fmt = renderer(MODEL)
    jfmt = renderer(JUDGE)
    service = tinker.ServiceClient(display_name="FinRank-Mini-GRPO-01")
    status = "errored"
    try:
        judge = service.create_sampling_client(base_model=JUDGE).result()
        last = max([0] + [i for i in range(1, 6) if (OUT / f"state{i}.json").exists()])
        if mode == "after":
            assert last == 5
        if any((OUT / f"update{i}.pending").exists() for i in range(last + 1, 6)):
            raise RuntimeError("review interrupted update")
        if last:
            path = read(OUT / f"state{last}.json")["path"]
            tc = service.create_training_client_from_state_with_optimizer(
                path, base_model=MODEL
            ).result()
        else:
            tc = service.create_lora_training_client(
                base_model=MODEL, rank=16, seed=0
            ).result()
        actor = tc.save_weights_and_get_sampling_client().result()
        for step in range(last + 1, 6):
            start = 30 + (step - 1) * 20
            print("collecting batch", step, flush=True)
            groups = collect(actor, fmt, judge, jfmt, "train", range(start, start + 20))
            train_batch(tc, groups, step)
            state = tc.save_state(
                f"finrank01-step{step}", ttl_seconds=604800 if step == 5 else 86400
            ).result()
            save(OUT / f"state{step}.json", dict(path=state.path, created=time.time()))
            actor = tc.save_weights_and_get_sampling_client().result()
        collect(actor, fmt, judge, jfmt, "after", range(30))
        status = "success"
    finally:
        service.close(status=status).result()
        print("training session closed", status)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        t = read(next((OUT / "before").glob("???-?.json")))["turns"][0]
        d = datum(t, 2.0)
        print("datum and rendering OK", len(d.model_input.to_ints()), len(t["ids"]))
    else:
        main(sys.argv[1])
