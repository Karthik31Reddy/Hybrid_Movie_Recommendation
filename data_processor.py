import pandas as pd
import numpy as np
import pickle
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import ast

class MovieDataProcessor:
    def __init__(self):
        self.movies_df = None
        self.credits_df = None
        self.processed_data = None
        
    def load_data(self):
        """Load TMDB movies and credits data"""
        print("Loading TMDB dataset...")
        self.movies_df = pd.read_csv('tmdb_5000_movies.csv')
        self.credits_df = pd.read_csv('tmdb_5000_credits.csv')
        print(f"Loaded {len(self.movies_df)} movies and {len(self.credits_df)} credits")
        
    def clean_data(self):
        """Clean and preprocess the data"""
        print("Cleaning data...")
        
        # Merge movies and credits on movie_id and id
        self.movies_df = self.movies_df.merge(self.credits_df, left_on='id', right_on='movie_id', how='left')
        
        # Clean text fields
        self.movies_df['overview'] = self.movies_df['overview'].fillna('')
        self.movies_df['title_x'] = self.movies_df['title_x'].fillna('Unknown')
        
        # Extract genres
        self.movies_df['genres'] = self.movies_df['genres'].apply(self._extract_genres)
        
        # Extract cast and crew
        self.movies_df['cast'] = self.movies_df['cast'].apply(self._extract_cast)
        self.movies_df['crew'] = self.movies_df['crew'].apply(self._extract_crew)
        
        # Create text features for BERT
        self.movies_df['text_features'] = self.movies_df.apply(self._create_text_features, axis=1)
        
        print("Data cleaning completed")
        
    def _extract_genres(self, genres_str):
        """Extract genres from JSON string"""
        try:
            if pd.isna(genres_str):
                return []
            genres = ast.literal_eval(genres_str)
            return [genre['name'] for genre in genres]
        except:
            return []
    
    def _extract_cast(self, cast_str):
        """Extract top cast members"""
        try:
            if pd.isna(cast_str):
                return []
            cast = ast.literal_eval(cast_str)
            return [person['name'] for person in cast[:5]]  # Top 5 cast members
        except:
            return []
    
    def _extract_crew(self, crew_str):
        """Extract key crew members"""
        try:
            if pd.isna(crew_str):
                return []
            crew = ast.literal_eval(crew_str)
            directors = [person['name'] for person in crew if person['job'] == 'Director']
            return directors
        except:
            return []
    
    def _create_text_features(self, row):
        """Create text features for BERT embeddings"""
        features = []
        
        # Title
        features.append(str(row['title_x']))
        
        # Overview
        if row['overview']:
            features.append(str(row['overview']))
        
        # Genres
        if row['genres']:
            features.append(' '.join(row['genres']))
        
        # Cast
        if row['cast']:
            features.append(' '.join(row['cast']))
        
        # Crew (directors)
        if row['crew']:
            features.append(' '.join(row['crew']))
        
        return ' '.join(features)
    
    def create_synthetic_ratings(self, num_users=1000, sparsity=0.95):
        """Create synthetic user ratings for SVD training"""
        print("Creating synthetic ratings...")
        
        ratings = []
        num_movies = len(self.movies_df)
        
        # Create ratings based on movie popularity and genres
        for user_id in range(num_users):
            # Each user rates some movies
            num_ratings = int(num_movies * (1 - sparsity))
            
            # Select movies to rate (biased towards popular movies)
            popular_movies = self.movies_df.nlargest(int(num_movies * 0.3), 'popularity')
            other_movies = self.movies_df.drop(popular_movies.index)
            
            # Rate popular movies more frequently
            popular_ratings = np.random.choice(popular_movies.index, 
                                             size=min(int(num_ratings * 0.7), len(popular_movies)), 
                                             replace=False)
            other_ratings = np.random.choice(other_movies.index, 
                                           size=min(int(num_ratings * 0.3), len(other_movies)), 
                                           replace=False)
            
            all_ratings = list(popular_ratings) + list(other_ratings)
            
            for movie_idx in all_ratings:
                movie = self.movies_df.iloc[movie_idx]
                
                # Generate rating based on movie quality and popularity
                base_rating = movie['vote_average'] / 2  # Convert to 1-5 scale
                popularity_bonus = min(movie['popularity'] / 100, 1) * 0.5
                
                # Add some randomness
                rating = base_rating + popularity_bonus + np.random.normal(0, 0.5)
                rating = max(1, min(5, rating))  # Clamp to 1-5
                
                ratings.append({
                    'user_id': user_id,
                    'movie_id': movie['id'],
                    'rating': round(rating, 1)
                })
        
        return pd.DataFrame(ratings)
    
    def save_processed_data(self, filename='processed_movie_data.pkl'):
        """Save processed data"""
        print(f"Saving processed data to {filename}...")
        
        data = {
            'movies': self.movies_df,
            'text_features': self.movies_df['text_features'].tolist(),
            'movie_ids': self.movies_df['id'].tolist(),
            'titles': self.movies_df['title_x'].tolist(),
            'genres': self.movies_df['genres'].tolist(),
            'overviews': self.movies_df['overview'].tolist(),
            'popularity': self.movies_df['popularity'].tolist(),
            'vote_average': self.movies_df['vote_average'].tolist()
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(data, f)
        
        print("Processed data saved successfully")
    
    def process_data(self):
        """Complete data processing pipeline"""
        self.load_data()
        self.clean_data()
        self.save_processed_data()
        return self.movies_df

if __name__ == "__main__":
    processor = MovieDataProcessor()
    movies_df = processor.process_data()
    print(f"Data processing completed. Processed {len(movies_df)} movies.") 