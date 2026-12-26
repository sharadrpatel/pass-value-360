# Pass value 360

A pass completion rate rewards the safe ball sideways. To judge a decision you need to know what else was
on. StatsBomb's 360 data records where every visible player stood at the moment of each pass, so for all of a
passer's options this project estimates:

1. how likely a typical player is to choose it,
2. how likely it is to arrive,
3. what it is worth, in expected goals over the next 15 seconds.

![Example](results/figures/example.png)

The models were trained on Euro 2020, World Cup 2022, Women's Euro 2022 and the 2023 Women's World Cup, then
tested on two later tournaments, Euro 2024 and Women's Euro 2025: 51,408 passes in 82 matches.

## Results on the held-out tournaments

| | Finds the chosen teammate | ...in its top 3 | Choice log loss | Completion AUC | Completion log loss |
|---|---|---|---|---|---|
| Distance only | 35.4% | 76.9% | 1.592 | 0.619 | 0.377 |
| Boosted trees, 21 hand-made features | 55.3% | 89.1% | 1.183 | 0.920 | 0.2286 |
| **Transformer on raw positions** | **57.7%** | **89.9%** | **1.114** | **0.922** | **0.2262** |

There are 6.9 options per pass on average. The transformer predicts choices clearly better than the trees (log loss
−0.069, CI −0.073 to −0.065, resampling matches). For completion its edge is real but tiny (−0.0024, CI −0.0039 to
−0.0009). Good hand-made features get you most of the way there.

![Calibration](results/figures/calibration.png)

Values hold up too. Sorting test passes into tenths by predicted value, the top tenth was followed by 0.035
expected goals (predicted 0.038) and the bottom tenth by −0.003 (predicted −0.003).

![Value](results/figures/value.png)

## Who was a failed pass meant for?

The data gives the point where a failed pass was cut out, not who it was aimed at. Ignoring this
teaches a model that passes into defenders fail, which is circular. I infer the intended receiver from the line
of the pass, preferring teammates just beyond the interception.

To check the rule I cut completed passes short at a random point and asked it to name the known receiver. It was
right 96% of the time. Real failures are often misdirected, so expect it to do worse on them.

An AUC of 0.92 made me suspect the rule was leaking the answer, so `sensitivity.py` tries to break it. Keeping only
failures within a yard of a teammate's line gives 0.908; labelling completed passes with the same rule gives 0.921.

## Do not rank players with this

`results/players.csv` scores decisions (value of the pass chosen, less the average value a typical player would have got) and
execution. The names near the top look sensible, but one tournament is too short: comparing random halves of each
player's passes gives a reliability of 0.38 for decisions and 0.33 for execution, for 159 players with at least
100 passes. Around 0.7 is a common minimum for judging individuals.

## The network

Each player is a token, so the network accepts any number of players in any order. Whether a passing lane is blocked
depends on three players at once: passer, receiver and defender. Plain attention has to discover that, so each
attention head also gets a learned bias computed from where one player sits relative to another's lane.
It has 106,000 parameters and trains on a laptop CPU.

## Try it

`web/index.html` is a small game: 24 real situations drawn at random from the test tournaments, where you choose the
pass and then see what the player did and how the model rated each option. `web/export.py` holds the sampling rules
and writes `web/situations.json`; the page is `web/template.html` with that file pasted in.

## Limits

- The camera does not see everyone. Passes whose receiver was probably out of view are dropped, which keeps 79% of
  completed passes and only 58% of failed ones, so completion chances run a little high.
- Positions are a snapshot. There is no speed or direction, so runs in behind are undervalued.
- Expected goals over 15 seconds misses slow build-up play.
- One of the 292 matches is skipped because its 360 file is corrupt at the source.

## Run it

```bash
conda create -n passvalue python=3.12 && conda activate passvalue
pip install -r requirements.txt
python download.py     # about 2.8 GB
python build.py
python run.py
python sensitivity.py
python figures.py
python -m pytest
```

Data: [StatsBomb open data](https://github.com/statsbomb/open-data), used under its user agreement, which asks anyone
publishing work based on it to credit StatsBomb and show its logo.
