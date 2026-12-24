
##Q1. Load the dataset. How many rows and columns? Print numeric summary statistics

import pandas as pd

df = pd.read_csv("movies.csv")

print("Rows and columns:", df.shape)

print("\nNumeric summary:")
print(df.describe().round(2))

##Q2. Check missing values and zeros in budget and revenue. Why are zeros a problem, and how
#should they be handled?

required = ["budget", "revenue", "popularity", "runtime",
 "vote_average", "title", "genres"]
print("Missing values:")
print(df[required].isna().sum())
print("\nZero budget/revenue:")
print((df[["budget", "revenue"]] == 0).sum())
before = len(df)
df = df.dropna(subset=required)
df = df[(df["budget"] > 0) & (df["revenue"] > 0)].copy()
print("Rows removed:", before - len(df))

##Q3. Create success = 1 when revenue > budget. What proportion succeeds? Is the dataset
##balanced?

df["success"] = (df["revenue"] > df["budget"]).astype(int)
success_rate = df["success"].mean()
print("Successful movies:", round(success_rate * 100, 2), "%")
print("Class counts:")
print(df["success"].value_counts())
print("Class proportions:")
print(df["success"].value_counts(normalize=True).round(3))

#Q4. How will genres be processed?

import ast

def get_genres(value):
    try:
        items = ast.literal_eval(value) if isinstance(value, str) else []
        return [item["name"] for item in items if isinstance(item, dict) and "name" in item]

    except (ValueError, SyntaxError, TypeError):
        return []

df["genre_list"] = df["genres"].apply(get_genres)

genre_df = df.explode("genre_list").dropna(subset=["genre_list"])

print(genre_df[["title", "genre_list"]].head())

##STAGE 2 — Exploratory Data Analysis (EDA)

##Q1. Plot Budget vs Revenue. Do higher budgets tend to earn higher revenue?

import matplotlib.pyplot as plt
import seaborn as sns
import os
os.makedirs("assets", exist_ok=True)
sns.set_theme(style="whitegrid")
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="budget", y="revenue",
 hue="success", alpha=0.6, s=18)
limit = max(df["budget"].max(), df["revenue"].max())
plt.plot([0, limit], [0, limit], "k--", label="Break-even")
plt.title("Budget vs Revenue")
plt.tight_layout()
plt.savefig("assets/budget_vs_revenue.png", dpi=150)
plt.close()

##Q2. Which genres are most common, and which tend to be most successful?

genre_summary = (
 genre_df.groupby("genre_list")["success"]
 .agg(movie_count="count", success_rate="mean")
 .sort_values("movie_count", ascending=False)
)
print(genre_summary.round(3))
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
genre_summary["movie_count"].sort_values().plot.barh(
 ax=axes[0], title="Movies per genre")
genre_summary["success_rate"].sort_values().plot.barh(
 ax=axes[1], title="Success rate by genre")
plt.tight_layout()
plt.savefig("assets/genres.png", dpi=150)
plt.close()

##Q3. How do popularity, runtime, and vote_average relate to success?

features = ["popularity", "runtime", "vote_average"]
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, feature in zip(axes, features):
 sns.boxplot(data=df, x="success", y=feature, ax=ax)
 ax.set_title(feature)
plt.tight_layout()
plt.savefig("assets/features_by_success.png", dpi=150)
plt.close()
print(df.groupby("success")[features].mean().round(2))

##Q4. Produce a correlation heatmap. Which pairs are strongly correlated?

numeric_cols = ["budget", "revenue", "popularity",
 "runtime", "vote_average", "success"]
corr = df[numeric_cols].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap="coolwarm",
 center=0, fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("assets/correlation_heatmap.png", dpi=150)
plt.close()
print(corr.round(2))


##STAGE 3 — Statistical Testing
##Q1. Run a T-test: does a numeric feature differ between successful and unsuccessful movies?

from scipy import stats
successful = df.loc[df["success"] == 1, "popularity"]
unsuccessful = df.loc[df["success"] == 0, "popularity"]
t_stat, p_value = stats.ttest_ind(
 successful, unsuccessful, equal_var=False
)
print("t-statistic:", round(t_stat, 3))
print("p-value:", p_value)
print("Significant difference:", p_value < 0.05)

##Q2. Run a Chi-Square test: is genre associated with success?

from scipy.stats import chi2_contingency
table = pd.crosstab(genre_df["genre_list"], genre_df["success"])
chi2, p_value, dof, expected = chi2_contingency(table)
print("Chi-square:", round(chi2, 3))
print("Degrees of freedom:", dof)
print("p-value:", p_value)
print("Minimum expected count:", expected.min())

##STAGE 4 — Predictive Modeling (Random Forest)
##Q1. Select features and target. Which columns are included and excluded?

# One-hot encode each movie's genre list
genre_features = (
 df["genre_list"].apply(lambda values: values)
)
genre_dummies = (
 df[["success"]].join(
 df["genre_list"].explode().str.get_dummies()
 ).groupby(level=0).max().drop(columns="success")
)
genre_dummies = genre_dummies.reindex(df.index, fill_value=0)
X = pd.concat([
 df[["budget", "popularity", "runtime", "vote_average"]],
 genre_dummies
], axis=1)
y = df["success"]
print("Genre features:")
print(genre_dummies.head())

print("\nInput features (X):")
print(X.head())

print("\nTarget variable (y):")
print(y.head())

print("\nX shape:", X.shape)
print("y shape:", y.shape)

##Q2. Split into training and test sets. Why is a test set important?

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)

##Q3. Train a Random Forest Classifier. How does it predict?

from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(
 n_estimators=200,
 min_samples_leaf=5,
 class_weight="balanced",
 random_state=42,
 n_jobs=-1
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print("Model training completed!")

print("\nFirst 10 predictions:")
print(predictions[:10])

print("\nTotal predictions:", len(predictions))

##Q4. Evaluate with accuracy, precision, recall, and a confusion matrix

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)

print("Accuracy:", accuracy_score(y_test, predictions))

print("Precision:", precision_score(
    y_test, predictions, zero_division=0
))

print("Recall:", recall_score(
    y_test, predictions, zero_division=0
))

print("\nClassification Report:")
print(classification_report(
    y_test, predictions, zero_division=0
))

cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()

plt.savefig("assets/confusion_matrix.png", dpi=150)
#plt.show()
plt.close()

##Q5. Inspect feature importance. Which features matter most?

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("Top 10 Important Features:")
print(importance.head(10).round(3))

plt.figure(figsize=(7, 5))

importance.head(10).sort_values().plot.barh(
    title="Top 10 Feature Importances"
)

plt.xlabel("Importance Score")
plt.tight_layout()

plt.savefig("assets/feature_importance.png", dpi=150)

#plt.show()
plt.close()




# ==================================
# EXPORT RESULTS FOR POWER BI
# ==================================

import os
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)

os.makedirs("powerbi_export", exist_ok=True)

# 1. Main movie data
movies = df.copy()
movies["movie_id"] = movies.index

movies[[
    "movie_id", "title", "budget", "revenue",
    "popularity", "runtime", "vote_average", "success"
]].to_csv("powerbi_export/movies.csv", index=False)

# 2. Genre data
genres = genre_df[["genre_list"]].copy()
genres["movie_id"] = genres.index
genres = genres.rename(columns={"genre_list": "genre"})

genres[["movie_id", "genre"]].to_csv(
    "powerbi_export/movie_genres.csv", index=False
)

# 3. Genre summary
genre_summary.reset_index().to_csv(
    "powerbi_export/genre_summary.csv", index=False
)

# 4. Actual vs predicted results
prediction_data = df.loc[
    X_test.index, ["title", "success"]
].copy()

prediction_data["movie_id"] = prediction_data.index
prediction_data["predicted_success"] = predictions

prediction_data.to_csv(
    "powerbi_export/predictions.csv", index=False
)

# 5. Feature importance
pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
}).sort_values(
    "importance", ascending=False
).to_csv("powerbi_export/feature_importance.csv", index=False)

# 6. Model performance
pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
    "Score": [
        accuracy_score(y_test, predictions),
        precision_score(y_test, predictions, zero_division=0),
        recall_score(y_test, predictions, zero_division=0),
        f1_score(y_test, predictions, zero_division=0)
    ]
}).to_csv("powerbi_export/model_metrics.csv", index=False)

# 7. Confusion matrix
pd.DataFrame(
    cm,
    index=["Actual 0", "Actual 1"],
    columns=["Predicted 0", "Predicted 1"]
).to_csv("powerbi_export/confusion_matrix.csv")

# 8. Correlation
corr.to_csv("powerbi_export/correlation.csv")

print("All Power BI files exported successfully!")

import os

print("Current working directory:", os.getcwd())
print("Export folder location:", os.path.abspath("powerbi_export"))












