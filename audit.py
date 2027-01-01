"""Independent offline checks of the retained trajectories and blinded judge decisions."""

import json
import random
import re
from collections import Counter
from statistics import mean

from env_fin import JUDGE, MODEL, OUT, ROOT, action, read, save, score


def audit():
    cases = read(OUT / "cases.json")
    assert len(cases) == 130
    counters = Counter()
    update_stats = []
    for stage, indices in [
        ("before", range(30)),
        ("train", range(30, 130)),
        ("after", range(30)),
    ]:
        for i in indices:
            c = cases[i]
            files = OUT / stage
            scores = read(files / f"{i:03}-grade.json")
            decisions = None
            for f in sorted(files.glob(f"{i:03}-grade.judge?")):
                raw = read(f)
                counters["grader_calls"] += 1
                try:
                    d = json.loads(
                        re.search(r"\[[\s,truefals]+\]", raw["text"]).group(0)
                    )
                    assert len(d) == 4 and all(type(x) == bool for x in d)
                except (ValueError, AttributeError, AssertionError):
                    counters["grader_unusable"] += 1
                    continue
                decisions = d
                break
            assert decisions is not None
            order = list(range(4))
            random.Random(767 + i).shuffle(order)
            for j in range(4):
                r = read(files / f"{i:03}-{j}.json")
                assert r["id"] == c["id"] and r["j"] == j and r["i"] == i
                opened = []
                for s, t in enumerate(r["turns"]):
                    assert t["seed"] == 500000 + 100 * i + 10 * j + s
                    op, val = action(t["text"], opened)
                    assert op == t["op"] and val == t["value"]
                    assert op == "read" or s == len(r["turns"]) - 1
                    if op == "read":
                        opened.append(val)
                    counters["actor_calls"] += 1
                assert op != "read" and val == r["answer"] and opened == r["opened"]
                assert scores[j] == score(
                    c, opened, bool(val) and decisions[order.index(j)]
                )
                counters[stage] += 1
                if not val:
                    counters[stage + "_invalid"] += 1
                if r["turns"][-1]["finish"] == "MALFORMED" and not val:
                    counters[stage + "_malformed"] += 1
                if stage == "train" and scores[j]["reward"] != mean(
                    x["reward"] for x in scores
                ):
                    counters["step" + str(1 + (i - 30) // 20)] += sum(
                        len(t["ids"]) for t in r["turns"]
                    )
            if stage == "train" and len({x["reward"] for x in scores}) > 1:
                counters["active_groups"] += 1
    assert counters["before"] == counters["after"] == 120 and counters["train"] == 400
    for i in range(1, 6):
        info = read(OUT / f"update{i}.json")
        assert info["generated"] == counters[f"step{i}"]
        assert read(OUT / f"state{i}.json")["path"]
        update_stats.append(info)
    assert counters["active_groups"] == sum(x["active"] for x in update_stats)
    save(
        ROOT / "audit.json",
        dict(actor=MODEL, judge=JUDGE, counts=dict(counters), steps=update_stats),
    )
    print(counters)


if __name__ == "__main__":
    audit()
