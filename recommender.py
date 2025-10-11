import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import ast

# Loading dataset
movies = pd.read_csv(r"L:\Self\Movie-recommendation-system\dataset\tmdb_5000_movies.csv")
credits = pd.read_csv(r"L:\Self\Movie-recommendation-system\dataset\tmdb_5000_credits.csv")

movies = movies.merge(credits, left_on='id', right_on='movie_id')

# Parse first 5 actors from cast
movies['cast'] = movies['cast'].apply(lambda x: [i['name'] for i in ast.literal_eval(x)][:5] if pd.notna(x) else [])

# Parse director from crew
movies['director'] = movies['crew'].apply(lambda x: [i['name'] for i in ast.literal_eval(x) if i['job']=="Director"][:1] if pd.notna(x) else [])
# Apply to necessary columns
movies['combined'] = movies['overview'].fillna('') + ' ' + \
                     movies['genres'].apply(lambda x: ' '.join([i['name'] for i in ast.literal_eval(x)])) + ' ' + \
                     movies['keywords'].apply(lambda x: ' '.join([i['name'] for i in ast.literal_eval(x)])) + ' ' + \
                     movies['cast'].apply(lambda x: ' '.join(x)) + ' ' + \
                     movies['director'].apply(lambda x: ' '.join(x))

# Combining features
movies['combined'] = movies['overview'].fillna('') + ' ' + \
                     movies['genres'].apply(lambda x: ' '.join(x)) + ' ' + \
                     movies['keywords'].apply(lambda x: ' '.join(x)) + ' ' + \
                     movies['cast'].apply(lambda x: ' '.join(x)) + ' ' + \
                     movies['director'].apply(lambda x: ' '.join(x))

# TF-IDF Vectorization
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies["combined"])

# Compute similarity
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Build index lookup
indices = pd.Series(movies.index, index=movies['original_title'].str.lower()).drop_duplicates()

def get_recommendations(title, n=10):
    title = title.lower()
    if title not in indices:
        return []
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:n+1]
    movie_indices = [i[0] for i in sim_scores]
    return movies['original_title'].iloc[movie_indices].tolist()
