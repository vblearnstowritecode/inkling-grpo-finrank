"""Standalone local, interactive review of matched attempts. No service IDs or private model reasoning."""

import json

from env_fin import ROOT, clean


def render(stats, groups, cases):
    data = []
    for i, c in enumerate(cases[:30]):
        trials = []
        for j in range(4):
            trials.append(
                [
                    {
                        k: r[k]
                        for k in (
                            "answer",
                            "correct",
                            "reward",
                            "route",
                            "seed",
                            "complete",
                            "extra",
                        )
                    }
                    for r in (groups["before"][4 * i + j], groups["after"][4 * i + j])
                ]
            )
        data.append(
            dict(
                company=c["ticker"],
                question=c["question"],
                reference=c["answer"],
                id=c["id"],
                trials=trials,
                cards={
                    k: dict(preview=clean(p["text"])[:110], **p)
                    for k, p in c["cards"].items()
                },
            )
        )
    html = (ROOT / "view_template.html").read_text(encoding="utf8")
    (ROOT / "investigations.html").write_text(
        html.replace(
            "/*DATA*/", json.dumps(dict(stats=stats, data=data)).replace("<", "\\u003c")
        ),
        encoding="utf8",
    )
