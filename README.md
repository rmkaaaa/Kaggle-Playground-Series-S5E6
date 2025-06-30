# Ranking fertilizers

[Challenge](https://www.kaggle.com/competitions/playground-series-s5e6)

## Method

Use a stratified 20% holdout and rank three distinct classes. A correct guess earns 1, 1/2 or 1/3 according to position. Compare class frequencies, a tree and two boosted models.

## Results

Boosting reached MAP@3 of 0.31896 versus 0.27848 for the prior. Nutrient totals and differences lowered the score to 0.31791.

[Results table](scores.csv)

Для итогового прогноза выбран бустинг на исходных признаках.

Git author and committer dates were reconstructed retrospectively to reflect a 2025 study schedule.
