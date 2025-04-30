# Podcast listening time

[Kaggle](https://www.kaggle.com/competitions/playground-series-s5e4)

## Method

The 750,000 episodes split into 600,000 training and 150,000 validation rows. Compare the mean, length regression and histogram boosting with increasing feature sets. Guest availability, episode number and ads per hour complement the raw attributes. Categories are learned on training rows only.

## Results

RMSE fell from 27.126 minutes for a constant to 13.504 using length alone. Numeric trees reached 13.121 and the full 31-leaf model reached 13.048. Different episodes of a show can occur on both sides of this split. Performance on unseen podcasts remains open.

[Full comparison](scores.csv)

Длительность выпуска объясняет основную часть улучшения. Дополнительные признаки и бустинг снизили ошибку ещё на 0,46 минуты.

## Reproduce

Place train.csv, test.csv and sample_submission.csv under `data/`. From the repository root, use Python 3.12 in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
shasum -a 256 -c inputs.sha256
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python train.py
python -m unittest
```

The local submission.csv stays outside Git. No leaderboard submission is included.

Git author and committer dates were reconstructed retrospectively to reflect a 2025 study schedule.
