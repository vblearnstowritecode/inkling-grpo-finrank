# Replicate the FinRank investigation

## Check the published scores offline

Use Python 3.12 from the repository root. No GPU or credentials are needed for this check.

    python -m unittest -v test_scores

The test reads scores.csv and summary.json. It checks the evidence reward, batch means,
and matched attempts. The PNG shows the original rewards. Loss values were not retained.

## Prepare a fresh run

Use a fresh checkout with a separate parent directory. The scripts store private files in
../private/finrank/run02 and reuse existing records. Never combine two runs there.
The original environment was Ubuntu on WSL with Python 3.12.3. Tinker hosts the GPU.
The original run used the free Inkling 2 Mini tier and paid Inkling 2 Small grading.
Check access and current pricing before sampling.

    python3.12 -m venv .venv
    source .venv/bin/activate
    pip install tinker==0.43.0 tinker-cookbook==0.8.5
    mkdir -p ../private/finrank
    curl -fL https://raw.githubusercontent.com/datanxt/FinRank/main/FinRank.jsonl -o ../private/finrank/FinRank.jsonl
    echo "bf03090f4fbedc14d4794749e950f4d9ff2003959f57b3e397e3468774c09caf  ../private/finrank/FinRank.jsonl" | sha256sum -c -
    python env_fin.py
    python -m unittest -v test_env

Stop if the source checksum differs. The trajectory test checks saved episodes only once they exist.

## Run on Tinker

Set TINKER_API_KEY via your secret manager. These commands consume credits.
Run each command only after the preceding one succeeds.

    python actor.py before
    python learn.py train
    python -m unittest discover -v
    python audit.py
    python results.py

actor.py collects the baseline and grades trials. learn.py trains and runs the final test.
audit.py checks the raw records. results.py replaces the local score exports and calls
viewer.py with view_template.html to generate investigations.html. Open that file locally.
test_scores.py checks the original published results. New samples may differ, so run that
check before replacing the exports. Keep the raw traces and generated HTML private.

See [REPLAY.md](./REPLAY.md) for data attribution, split, model settings and checkpoint handling.
