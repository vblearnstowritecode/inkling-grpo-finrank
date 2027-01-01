import unittest

from env_fin import OUT, action, prompt, read, score, signature

cases = read(OUT / "cases.json")


class EnvironmentTests(unittest.TestCase):
    def test_sets(self):
        self.assertEqual(len(cases), 130)
        self.assertEqual(len({signature(c["question"]) for c in cases}), 130)
        self.assertFalse(
            {c["ticker"] for c in cases[:30]} & {c["ticker"] for c in cases[30:]}
        )

        def evidence(group):
            return {signature(p["text"]) for c in group for p in c["cards"].values()}

        self.assertFalse(evidence(cases[:30]) & evidence(cases[30:]))
        for c in cases:
            self.assertEqual(len(evidence([c])), 7)
            self.assertIn(sum(p["gold"] for p in c["cards"].values()), [1, 2, 3])

    def test_blind(self):
        for c in cases:
            altered = dict(
                c,
                answer="do not reveal",
                cards={k: dict(p, gold=not p["gold"]) for k, p in c["cards"].items()},
            )
            self.assertEqual(prompt(c, []), prompt(altered, []))
            self.assertEqual(prompt(c, ["B"]), prompt(altered, ["B"]))

    def test_budget(self):
        self.assertEqual(action("READ B", ["B"])[0], "invalid")
        self.assertEqual(action("READ C", list("ABDEF"))[0], "invalid")
        self.assertEqual(action("READ D", []), ("read", "D"))
        self.assertEqual(action("READ A and B", [])[0], "invalid")
        self.assertEqual(
            action("FINAL 120 million", list("ABCDE")), ("final", "120 million")
        )

    def test_rewards(self):
        for c in cases:
            good = [k for k, v in c["cards"].items() if v["gold"]]
            bad = [k for k in c["cards"] if k not in good]
            self.assertEqual(score(c, good[:-1], True)["reward"], 0)
            for n in range(6 - len(good)):
                self.assertEqual(score(c, good + bad[:n], True)["reward"], 10 - 2 * n)
                self.assertEqual(score(c, good + bad[:n], False)["reward"], 0)

    def test_trajectories(self):
        for folder in ("before", "train", "after"):
            for path in (OUT / folder).glob("???-?.json"):
                r = read(path)
                c = cases[r["i"]]
                opened = []
                self.assertEqual(c["id"], r["id"])
                self.assertLessEqual(len(r["turns"]), 6)
                for t in r["turns"]:
                    self.assertEqual(len(t["ids"]), len(t["logp"]))
                    op, val = action(t["text"], opened)
                    self.assertEqual((op, val), (t["op"], t["value"]))
                    if op == "read":
                        opened.append(val)
                self.assertEqual(opened, r["opened"])
                self.assertEqual(r["answer"], val)
                grade = path.with_name(path.name[:3] + "-grade.json")
                if grade.exists():
                    result = read(grade)[r["j"]]
                    self.assertEqual(score(c, opened, result["correct"]), result)
                    if not r["answer"]:
                        self.assertFalse(result["correct"])
