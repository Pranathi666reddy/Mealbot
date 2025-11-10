# app.py
from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack
import os
from random import sample

app = Flask(__name__)

# --- Load dataset ---
DATA_PATH = os.path.join(os.path.dirname(__file__), 'data', 'cleaned_with_healthtags.csv')
print("Loading dataset from:", DATA_PATH)
df_all = pd.read_csv(DATA_PATH)

# --- Detect ingredients column ---
if 'ingredients_list' in df_all.columns:
    ing_col = 'ingredients_list'
elif 'Cleaned-Ingredients' in df_all.columns:
    ing_col = 'Cleaned-Ingredients'
elif 'TranslatedIngredients' in df_all.columns:
    ing_col = 'TranslatedIngredients'
else:
    ing_col = [c for c in df_all.columns if 'ingred' in c.lower()][0]

print("Ingredient column:", ing_col)

# --- Ensure Health_Tags column exists ---
if 'Health_Tags' not in df_all.columns:
    df_all['Health_Tags'] = ''  # fallback

# --- Numeric columns if available ---
numeric_cols = [c for c in ['calories', 'fat', 'carbohydrates', 'protein', 'cholesterol', 'sodium', 'fiber'] if c in df_all.columns]
scaler = None
if numeric_cols:
    scaler = StandardScaler()
    scaler.fit(df_all[numeric_cols].fillna(0))


# --- Feature builder ---
def build_features(df, vec):
    X_text = vec.transform(df[ing_col].fillna(''))
    if numeric_cols:
        X_num = scaler.transform(df[numeric_cols].fillna(0))
        X = hstack([X_text, X_num])
    else:
        X = X_text
    return X


# --- Flask routes ---
@app.route('/', methods=['GET', 'POST'])
def index():
    # prepare health options
    all_tags = set()
    for s in df_all['Health_Tags'].astype(str).fillna(''):
        for t in s.split(','):
            if t.strip():
                all_tags.add(t.strip())
    health_options = sorted(list(all_tags))

    if request.method == 'POST':
        user_ingredients = request.form.get('ingredients', '')
        health_sel = request.form.get('health_condition', '').strip()

        # filter by health condition if selected
        df = df_all.copy()
        if health_sel:
            df = df[df['Health_Tags'].str.contains(health_sel, case=False, na=False)].reset_index(drop=True)
            if df.shape[0] == 0:
                return render_template('index.html', health_options=health_options, message=f"No recipes for {health_sel}")

        # fit vectorizer to filtered df
        vec = TfidfVectorizer(max_features=1000, stop_words='english')
        vec.fit(df[ing_col].fillna(''))

        X = build_features(df, vec)

        # build user vector
        user_text_vec = vec.transform([user_ingredients])
        if numeric_cols:
            user_nums = np.zeros((1, len(numeric_cols)))
            user_vec = hstack([user_text_vec, user_nums])
        else:
            user_vec = user_text_vec

        # --- KNN random recipe selection ---
        knn = NearestNeighbors(n_neighbors=min(48, X.shape[0]), metric='euclidean')
        knn.fit(X)
        distances, indices = knn.kneighbors(user_vec, return_distance=True)

        # Convert indices to a flat list
        all_matches = list(indices[0])

        # Randomly pick up to 5 recipes from the top 20 (or less if fewer exist)
        num_to_show = min(12, len(all_matches))
        random_indices = sample(all_matches, num_to_show)

        # Get those random recipes
        results = df.iloc[random_indices].to_dict(orient='records')

        return render_template('results.html', recipes=results, health_sel=health_sel)

    else:
        return render_template('index.html', health_options=health_options)


# --- Run Flask app ---
if __name__ == "__main__":
    app.run(debug=True)
