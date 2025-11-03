# Music Genre Classification 🥁🎷🎸

Predict the **music genre** of a track from its audio-related metadata (energy, danceability, tempo, valence, etc.).  
This repository explores and compares several **machine learning** and **deep learning** models on a balanced dataset of **50,000 tracks / 10 genres**.

> 🇫🇷 Projet de Data Science visant à construire un classifieur de genres musicaux à partir de caractéristiques de morceaux (features de type Spotify). Plusieurs modèles sont testés (régression logistique, Random Forest, XGBoost, KNN, réseau de neurones) et comparés.

---

## 1. Problem Statement

Goal: **build a model that accurately predicts the music genre (`music_genre`) of a track** given numeric/categorical features such as:

- popularity
- acousticness
- danceability
- duration_ms
- energy
- instrumentalness
- liveness
- loudness
- speechiness
- tempo
- valence

We train multiple models and **compare their performance** to identify the most effective one.

---

## 2. Dataset

- **Size**: 50,005 rows → after cleaning: ~45,000 usable rows
- **Target**: `music_genre`
- **Classes (10, balanced ~5,000 each)**:
  - Electronic
  - Anime
  - Jazz
  - Alternative
  - Country
  - Rap
  - Blues
  - Rock
  - Classical
  - Hip-Hop

**Original columns** (18):

- Identifiers / metadata: `instance_id`, `artist_name`, `track_name`, `obtained_date`
- Categorical: `key` (C, C#, …), `mode` (Major/Minor), `tempo` (cleaned to float)
- Numeric audio features: `acousticness`, `danceability`, `duration_ms`, `energy`, `instrumentalness`, `liveness`, `loudness`, `speechiness`, `valence`
- Target: `music_genre`

**Preprocessing done**:

- Drop non-useful / high-cardinality text columns:  
  `instance_id`, `artist_name`, `track_name`, `key`, `mode`, `obtained_date`
- Remove rows where `tempo == "?"`
- Cast `tempo` → `float`
- Drop `NaN`
- Final feature matrix: **11 numeric features**
- Train/test split: **80% / 20%**
- Label encoding for target classes

---

## 3. Approach

We trained and evaluated several models:

1. **Logistic Regression** (`sklearn`)
2. **Random Forest Classifier** (`sklearn`)
3. **XGBoost** (`xgboost.XGBClassifier`)
4. **KNN** (with and without scaling, with PCA/LDA tests)
5. **Deep Learning** (simple MLP with Keras)

Each model is evaluated on **Accuracy** and we also print a **classification report** (precision/recall/F1 per genre) to see which genres are harder to classify.

---

## 4. Models & Results

### ✅ Best model: **XGBoost**

- **Accuracy**: ~**0.568**
- Stronger than Logistic Regression and Random Forest on this dataset
- Handles non-linear relations between features and genre
- Trained with **class weights** to keep the task balanced

### Other models

- Logistic Regression: ~**0.53** accuracy
- Random Forest: ~**0.56** accuracy
- KNN (scaled): ~**0.51** accuracy
- Deep Learning (basic MLP): ~**0.12** accuracy (underfitting in this setup)

📌 **Conclusion**: for tabular, numerical music-metadata data, **tree-based gradient boosting (XGBoost)** is the most effective among the tested models.

---

## 5. Project Structure

```text
.
├── data/
│   └── music_genre.csv
├── notebooks/
│   └── 01_exploration_and_models.ipynb
├── src/
│   ├── preprocess.py
│   ├── train_xgboost.py
│   └── evaluate.py
├── README.md
└── requirements.txt
```

## 6. How to Run

### 1. Clone the repo

```bash
git clone https://github.com/xxBWxx/music-genre-classification.git
cd music-genre-classification
```

### 2. Create env & install deps

```bash
pip install -r requirements.txt

# Requirements:
# pandas
# numpy
# scikit-learn
# xgboost
# matplotlib
# keras / tensorflow
```

### 3. Run the notebook or script

```bash
python src/train_xgboost.py
```

open the Jupyter notebook used in the analysis.

## 7. Possible Improvements / Future Work

- Add feature engineering (ratios, tempo bins, duration buckets)
- Try CatBoost / LightGBM for tabular boost models
- Hyperparameter tuning (GridSearchCV / Optuna) for XGBoost
- Export trained model (joblib) + add a small Streamlit app → “Upload track features → get predicted genre”
- Add confusion matrix to see which genres are confused (e.g. Rock vs Alternative, Rap vs Hip-Hop)
- Integrate with a real Spotify API feature extractor to make it closer to production
