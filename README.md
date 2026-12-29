# Predicting Titanic Survivors

A beginner machine learning project that predicts whether a passenger survived the Titanic, based on details such as sex, age and ticket class.

**Result:** the final model is about **83% accurate** on passengers it was not trained on. Always guessing "died" would score about 62% on this data.

## The data

The data is the [Titanic dataset from Kaggle](https://www.kaggle.com/competitions/titanic/data).

| File | Contents | Used here? |
|---|---|---|
| `data/train.csv` | 891 passengers, with the answer (`Survived`) | Yes |
| `data/test.csv` | Passengers without the answer, for Kaggle submissions | No |

`Survived` is what the model predicts: `0` = died, `1` = survived.

## How to run it

1. Create a virtual environment and activate it (macOS/Linux):

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. Install the libraries:

   ```bash
   pip install pandas numpy scikit-learn matplotlib ipykernel
   ```

3. Open `main.ipynb` in an editor that supports notebooks, such as VS Code. Choose the `venv` kernel, then **Run All**.

Built with Python 3.9, pandas 2.3.3, NumPy 2.0.2, scikit-learn 1.6.1 and matplotlib 3.9.4.

## What the data shows

- **Overall:** about 38% of passengers survived.
- **Sex:** about 74% of women survived, compared with 19% of men.
- **Ticket class:** 63% survived in 1st class, 47% in 2nd and 24% in 3rd.
- **Age:** children (12 and under) had the highest survival rate, at about 58%.

## How it works

1. **Feature engineering:** titles such as "Mr", "Miss" and "Master" are taken from `Name`. Uncommon titles are grouped as `Rare`.
2. **Removed columns:** `PassengerId`, `Name`, `Ticket` and `Cabin`. `Cabin` is about 77% empty.
3. **Missing values:** missing ages are filled with the median age. Missing ports (`Embarked`) are labelled "missing".
4. **Encoding:** `Sex`, `Embarked` and `Title` are one-hot encoded into yes/no columns.
5. **Splitting:** 80% of the passengers are used for training and 20% for the final test.
6. **Comparing:** four models are compared with 5-fold cross-validation on the training data.
7. **Tuning:** HistGradientBoosting is tuned with `RandomizedSearchCV`, which tries 10 random combinations of settings.

All preparation happens inside a scikit-learn `Pipeline`, so the model never learns from the data it is tested on.

## Results

### Comparing the models

| Model | Cross-validation accuracy |
|---|---|
| Logistic regression | 82.6% |
| HistGradientBoosting | 81.6% |
| Random forest | 80.1% |
| K-nearest neighbors | 71.6% |
| **HistGradientBoosting, tuned** | **82.0%** |

The random forest score changes slightly on each run because it has no fixed random seed.

HistGradientBoosting was picked for tuning because it was the best model before `Title` was added. With `Title`, logistic regression does about as well.

### The final model on the test set

Accuracy: **82.7%** (148 of 179 passengers)

| | Guessed died | Guessed survived |
|---|---|---|
| **Really died** | 91 | 14 |
| **Really survived** | 17 | 57 |

| | Precision | Recall |
|---|---|---|
| Died | 0.84 | 0.87 |
| Survived | 0.80 | 0.77 |

When the model says someone survived, it is right about 80% of the time. It finds about 77% of the real survivors, so it misses roughly 1 in 4.

## What I learned

- **Check which columns reach the model.** `ColumnTransformer` silently drops any column that isn't listed. Four useful columns were missing until I set `remainder="passthrough"`.
- **A new feature doesn't help every model.** Adding `Title` raised logistic regression from about 79% to 83%, but the tree models barely changed.
- **Accuracy isn't the whole story.** The confusion matrix, precision and recall show which kinds of mistakes a model makes.
- **Use the right metrics.** MSE, MAE and R² are for predicting amounts. They are in the notebook for practice only.

## Data bias

Women and 1st class passengers survived far more often, and the model learns those patterns. They reflect who was given a better chance in 1912, not who deserved one. A model trained on biased history repeats that bias, so its patterns should not be used as fair rules for real decisions.

## Limitations

- The test set has only 179 passengers, so small differences in score may be chance.
- I looked at test scores more than once while building the project, so the final score may be slightly optimistic.
- The numeric columns are not scaled, which probably hurts K-nearest neighbors and may slow down logistic regression's training.

## Possible next steps

- Scale the numeric columns with `StandardScaler`
- Tune logistic regression as well
- Try `GridSearchCV`, which tests every combination of settings
- Add a "has a recorded cabin" feature
