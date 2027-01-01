# Experiment and replay

Data source: [FinRank](https://github.com/datanxt/FinRank), annotations CC BY 4.0. Attribution and source information are in the [repository license](https://github.com/datanxt/FinRank/blob/main/LICENSE). Filing excerpts retain their original rights. This is an adapted seven-passage task, not an official benchmark score.

The local JSONL and private run02 records live under ../private/finrank. To validate without any network calls, run these commands in this folder:

    python -m unittest -q test_env
    python audit.py
    python results.py

The files before, train and after contain up to six model responses per episode with sampled IDs, log probabilities and prompt IDs for reproducibility. Keep them and the checkpoint paths private. No reference label or reference answer is supplied to Mini. The first smoke request in run01 exposed a renderer issue. A final text block with a proper end token is accepted even when the parser flags an earlier malformed block. Run02 uses this rule for every phase. The smoke request is excluded.

## Data

The split in env_fin.py uses seed 20270101. We select short records with one to three support passages and enough distinct negatives, shuffle seven cards and exclude training questions whose target company belongs to the held-out group. No evaluation passage text, normalized without punctuation or spaces, appears among the training candidates. Neither company representation nor number of required passages is balanced. The benchmark labels are treated as the evidence key even if other passages might suffice. A preview itself can contain an answer. The agent must still open the required passages to receive training reward.

## Model and training

Tinker alone. Inkling 2 Mini free-tier model, sampling temperature 0.8, effort 0, up to 3072 generated tokens per action, fixed seed per question/attempt/turn, same card order across the four attempts. Five batches of twenty questions, rank 16 LoRA with seed 0 and Adam learning rate 0.00002. The first sample in each batch comes from the current snapshot. Subtract the four-attempt mean from each reward, without standard deviation scaling. Skip zero advantages. Apply each nonzero result to that attempt's generated tokens at every step, zeroing prompt positions. This includes reasoning tokens, so longer responses can contribute more token terms. Accumulate Tinker PPO gradients over microbatches before one optimizer step.

Inkling 2 Small judges the shuffled answers jointly against the reference using no training status, open history, or reward information. Python rejects empty submissions and computes evidence coverage and reward. Invalid judge output gets bounded retries. scores.csv stores per-attempt outcomes. Summary intervals resample 30 questions as clusters, keeping all four trials and both phases paired. These are descriptive, not an independent replication or a guarantee that the judge is correct.

run.ps1 is the live Tinker launcher. Remote calls may consume credits. before runs the baseline. train resumes from the latest recorded optimizer checkpoint and performs the matched evaluation. Checkpoint settings request 24 hours for intermediate states and seven days for the final state. The local reference is not the weights. Do not duplicate an optimizer update with uncertain status. The scripts retain the existing private run folder for recovery. Use a fresh folder for a new experiment.
