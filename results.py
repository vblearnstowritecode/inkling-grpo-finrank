"""Offline replay and reporting. No model sessions."""

import csv
import random
from statistics import mean

from env_fin import OUT, ROOT, read, save, score

cases = read(OUT / "cases.json")


def records(stage):
    out = []
    for i in range(30, 130) if stage == "train" else range(30):
        path = OUT / stage / f"{i:03}-grade.json"
        if not path.exists():
            continue
        c = cases[i]
        group = read(path)
        center = mean(s["reward"] for s in group)
        for j, g in enumerate(group):
            r = read(OUT / stage / f"{i:03}-{j}.json")
            assert r["id"] == c["id"] and g == score(c, r["opened"], g["correct"])
            assert [t["seed"] for t in r["turns"]] == [
                500000 + 100 * i + 10 * j + k for k in range(len(r["turns"]))
            ]
            assert len(r["turns"]) == len(r["opened"]) + 1
            out.append(
                dict(
                    stage=stage,
                    i=i,
                    j=j,
                    company=c["ticker"],
                    id=c["id"],
                    seed=r["turns"][0]["seed"],
                    route="".join(r["opened"]),
                    required="".join(k for k, p in c["cards"].items() if p["gold"]),
                    valid=bool(r["answer"]),
                    generated=sum(len(t["ids"]) for t in r["turns"]),
                    input_tokens=sum(len(t["prompt_ids"]) for t in r["turns"]),
                    advantage=g["reward"] - center,
                    **g,
                    answer=r["answer"],
                )
            )
    return out


def stats(rs):
    if not rs:
        return {}
    supported = [r for r in rs if r["reward"] > 0]
    d = {
        k: mean(r[k] for r in rs)
        for k in (
            "valid",
            "correct",
            "reads",
            "recall",
            "complete",
            "extra",
            "reward",
            "generated",
            "input_tokens",
        )
    }
    return dict(
        n=len(rs),
        **d,
        correct_n=sum(r["correct"] for r in rs),
        valid_n=sum(r["valid"] for r in rs),
        supported_n=len(supported),
        supported_reads=mean(r["reads"] for r in supported) if supported else None,
        efficient=sum(r["reward"] == 10 for r in rs),
        positive_rate=len(supported) / len(rs),
    )


def compare(a, b):
    assert len(a) == len(b) == 120 and [(r["id"], r["seed"]) for r in a] == [
        (r["id"], r["seed"]) for r in b
    ]
    result = {}
    for k in ("correct", "reads", "recall", "reward", "valid", "complete", "extra"):
        diffs = [
            mean(b[i + j][k] - a[i + j][k] for j in range(4)) for i in range(0, 120, 4)
        ]
        rng = random.Random(616)
        boot = sorted(mean(rng.choices(diffs, k=30)) for _ in range(5000))
        result[k] = dict(
            change=mean(diffs),
            lower=boot[124],
            upper=boot[4874],
            higher=sum(x > 0 for x in diffs),
            lower_n=sum(x < 0 for x in diffs),
        )
    return result


def report():
    groups = {s: records(s) for s in ("before", "train", "after")}
    result = {s: stats(g) for s, g in groups.items()}
    for s, d in result.items():
        print(s, d)
    if len(groups["after"]) != 120:
        return
    result["changes"] = compare(groups["before"], groups["after"])
    fees = [read(f) for f in OUT.glob("*/*.judge?")]
    result["judge_estimate_usd"] = (
        sum(x["inputs"] * 0.30 + x["outputs"] for x in fees) / 1e6
    )
    result["steps"] = [read(OUT / f"update{i}.json") for i in range(1, 6)]
    assert len(groups["train"]) == 400
    print(result["changes"], result["judge_estimate_usd"])
    save(ROOT / "summary.json", result)
    with (ROOT / "scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        rows = [
            {k: v for k, v in r.items() if k != "answer"}
            for g in groups.values()
            for r in g
        ]
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    from viewer import render

    render(result, groups, cases)


if __name__ == "__main__":
    report()
