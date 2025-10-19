
# Movie Recommendation System

A **content-based movie recommender system** built with Python and Flask.  
It uses **TF-IDF** and **cosine similarity** to recommend movies based on genres, keywords, cast, director, and overview.

---

## Features

- Input a movie title and get **top 10 similar movies**.  
- Combines **overview, genres, keywords, cast, and director** into a single content vector.  
- Built with **Flask** for a simple web interface.  
- Lightweight and fast (works with a subset of the TMDB dataset).

---

## Dataset

This project uses the **TMDB 5000 Movies Dataset** from Kaggle:

- [TMDB 5000 Movies Metadata](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)
- [TMDB 5000 Credits](https://www.kaggle.com/datasets/tmdb/tmdb-5000-credits)

**Instructions:**

1. Download the CSVs from Kaggle.  
2. Place them in the `dataset/` folder:

