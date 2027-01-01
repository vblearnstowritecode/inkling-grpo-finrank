# Can Inkling 2 Mini learn to find better financial evidence?

## For Humans

Inkling got nine more answers right after training. Did it get better at financial reasoning?

We gave Mini seven passage previews from [FinRank](https://github.com/datanxt/FinRank).
It could open up to five passages before answering a question about a company filing.

A correct answer earned 10 points only if Mini opened all the required evidence.
Each extra passage cost two points. Other attempts earned zero.
Inkling 2 Small judged the answer against a reference. Python checked the passages.

We ran five GRPO updates on Tinker. Each batch had 20 new questions and four attempts per question.
Each green bar shows the score **before** Mini learned from that batch.
The blue bars compare the same 30 separate test questions, four attempts each.

![Training reward varied from 2.33 to 4.40. Test reward rose from 2.52 to 2.75 out of 10.](./batch_rewards.png)

| Test result | Before | After |
|---|---:|---:|
| Valid submissions | 89/120 | 107/120 |
| Correct answers | 71/120 | 80/120 |
| Correct with all required passages | 34/120 | 38/120 |
| Average share of required passages opened | 63.6% | 71.7% |

Mini finished more often and found more evidence.
On the 84 attempts where both versions submitted valid answers, correct answers fell from 68 to 65.
This small test leaves the reasoning question open.

## For Agents

Read [AGENT_REPLICATE.md](./AGENT_REPLICATE.md) for setup, commands, and replication steps.
