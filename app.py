import streamlit as st
import pickle
import pandas as pd
import numpy as np
import requests
import json
import os
from functools import lru_cache
from hybrid_recommender import HybridRecommender

# Page configuration
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# TMDB API for movie posters
TMDB_API_KEY = "YOUR_TMDB_API_KEY"  # Replace with your TMDB API key
session = requests.Session()
session.headers.update({'User-Agent': 'Mozilla/5.0'})

@lru_cache(maxsize=1000)
def fetch_poster(title):
    """Fetch movie poster from TMDB API"""
    default = "https://placehold.co/500x750?text=No+Poster"
    url = f"https://api.themoviedb.org/3/search/movie?api_key={TMDB_API_KEY}&query={title}"
    try:
        response = session.get(url, timeout=10)
        data = response.json()
        results = data.get('results', [])
        if results:
            poster_path = results[0].get('poster_path')
            return f"https://image.tmdb.org/t/p/w500{poster_path}" if poster_path else default
    except Exception:
        pass
    return default

def load_user_ratings(file='user_ratings.json'):
    """Load user ratings from file"""
    if os.path.exists(file):
        with open(file, 'r') as f:
            return json.load(f)
    return {}

def save_user_ratings(ratings, file='user_ratings.json'):
    """Save user ratings to file"""
    with open(file, 'w') as f:
        json.dump(ratings, f)

def main():
    st.title("🎬 Movie Recommendation System")
    st.markdown("---")
    
    # Load models and data
    try:
        recommender = HybridRecommender()
        recommender.load_models()
        st.success("✅ Models loaded successfully!")
    except Exception as e:
        st.error(f"❌ Error loading models: {str(e)}")
        st.info("Please run the model training scripts first:")
        st.code("python data_processor.py\npython svd_model.py\npython bert_embeddings.py")
        return
    
    # Load user ratings
    user_ratings = load_user_ratings()
    
    # Sidebar
    st.sidebar.header("🎯 Recommendation Options")
    
    # Recommendation type
    rec_type = st.sidebar.selectbox(
        "Recommendation Type",
        ["Movie-based (BERT)", "Collaborative (SVD)", "Hybrid (SVD + BERT)", "Browse Movies"]
    )
    
    if rec_type == "Movie-based (BERT)":
        st.header("🎭 Content-Based Recommendations (BERT)")
        st.markdown("Find similar movies based on content using BERT embeddings")
        
        # Movie selection
        movie_titles = recommender.titles
        selected_movie = st.selectbox("Select a movie:", movie_titles)
        
        # Parameters
        col1, col2, col3 = st.columns(3)
        with col1:
            top_n = st.slider("Number of recommendations", 3, 15, 8)
        with col2:
            show_similarity = st.checkbox("Show similarity scores", False)
        with col3:
            use_diverse = st.checkbox("Use diverse sampling", True)
        
        if st.button("Get Recommendations", type="primary"):
            with st.spinner("Finding similar movies..."):
                try:
                    if use_diverse:
                        recommendations = recommender.get_diverse_content_recommendations(
                            selected_movie, top_k=top_n
                        )
                    else:
                        recommendations = recommender.get_movie_based_recommendations(
                            selected_movie, top_k=top_n
                        )
                    
                    if recommendations:
                        st.subheader(f"🎯 Movies similar to '{selected_movie}'")
                        
                        # Show debug info
                        if st.checkbox("Show debug info", False):
                            st.write("**Debug Information:**")
                            st.write(f"- Using diverse sampling: {use_diverse}")
                            st.write(f"- Number of recommendations: {len(recommendations)}")
                            st.write(f"- Similarity range: {min([r['similarity'] for r in recommendations]):.3f} - {max([r['similarity'] for r in recommendations]):.3f}")
                        
                        # Display recommendations in a grid
                        cols = st.columns(min(4, len(recommendations)))
                        for i, rec in enumerate(recommendations):
                            with cols[i % 4]:
                                poster = fetch_poster(rec['title'])
                                st.image(poster, width=150)
                                st.write(f"**{rec['title']}**")
                                if show_similarity:
                                    st.write(f"Similarity: {rec['similarity']:.3f}")
                                
                                # Rating option
                                if st.button(f"Rate {rec['title']}", key=f"rate_bert_{i}"):
                                    rating = st.selectbox(f"Rate '{rec['title']}'", [1, 2, 3, 4, 5], key=f"rating_bert_{i}")
                                    if st.button("Save Rating", key=f"save_bert_{i}"):
                                        user_ratings[rec['title']] = rating
                                        save_user_ratings(user_ratings)
                                        st.success(f"Rating saved for {rec['title']}!")
                    else:
                        st.warning("No recommendations found.")
                        
                except Exception as e:
                    st.error(f"Error getting recommendations: {str(e)}")
    
    elif rec_type == "Collaborative (SVD)":
        st.header("👥 Collaborative Filtering (SVD)")
        st.markdown("Get recommendations based on user behavior patterns")
        
        # User ID input
        user_id = st.number_input("Enter User ID:", min_value=1, max_value=1000, value=1)
        
        # Parameters
        col1, col2 = st.columns(2)
        with col1:
            top_n = st.slider("Number of recommendations", 3, 15, 8)
        with col2:
            show_scores = st.checkbox("Show prediction scores", False)
        
        if st.button("Get Recommendations", type="primary"):
            with st.spinner("Finding collaborative recommendations..."):
                try:
                    recommendations = recommender.get_svd_recommendations(user_id, top_k=top_n)
                    
                    if recommendations:
                        st.subheader(f"🎯 Recommendations for User {user_id}")
                        
                        # Display recommendations
                        cols = st.columns(min(4, len(recommendations)))
                        for i, (movie_id, score) in enumerate(recommendations):
                            # Find movie title
                            movie_idx = recommender.movie_ids.index(movie_id)
                            title = recommender.titles[movie_idx]
                            
                            with cols[i % 4]:
                                poster = fetch_poster(title)
                                st.image(poster, width=150)
                                st.write(f"**{title}**")
                                if show_scores:
                                    st.write(f"Predicted Rating: {score:.2f}")
                                
                                # Rating option
                                if st.button(f"Rate {title}", key=f"rate_svd_{i}"):
                                    rating = st.selectbox(f"Rate '{title}'", [1, 2, 3, 4, 5], key=f"rating_svd_{i}")
                                    if st.button("Save Rating", key=f"save_svd_{i}"):
                                        user_ratings[title] = rating
                                        save_user_ratings(user_ratings)
                                        st.success(f"Rating saved for {title}!")
                    else:
                        st.warning("No recommendations found.")
                        
                except Exception as e:
                    st.error(f"Error getting recommendations: {str(e)}")
    
    elif rec_type == "Hybrid (SVD + BERT)":
        st.header("🔗 Hybrid Recommendations (SVD + BERT)")
        st.markdown("Combine collaborative and content-based filtering")
        
        # Input parameters
        col1, col2 = st.columns(2)
        with col1:
            user_id = st.number_input("User ID:", min_value=1, max_value=1000, value=1)
            movie_title = st.selectbox("Reference Movie:", recommender.titles)
        with col2:
            top_n = st.slider("Number of recommendations", 3, 15, 8)
            svd_weight = st.slider("SVD Weight", 0.0, 1.0, 0.4, 0.1)
            bert_weight = 1.0 - svd_weight
            st.write(f"BERT Weight: {bert_weight:.1f}")
        
        if st.button("Get Hybrid Recommendations", type="primary"):
            with st.spinner("Finding hybrid recommendations..."):
                try:
                    # Update weights
                    recommender.svd_weight = svd_weight
                    recommender.bert_weight = bert_weight
                    
                    recommendations = recommender.get_hybrid_recommendations(
                        user_id, movie_title, top_k=top_n
                    )
                    
                    if recommendations:
                        recommendations, explanations = recommendations
                        st.subheader(f"🎯 Hybrid Recommendations")
                        st.write(f"User {user_id} + Movie '{movie_title}'")
                        
                        # Show debug info
                        if st.checkbox("Show hybrid debug info", False):
                            st.write("**Hybrid Debug Information:**")
                            st.write(f"- SVD Weight: {svd_weight}")
                            st.write(f"- BERT Weight: {bert_weight}")
                            st.write(f"- Number of recommendations: {len(recommendations)}")
                            st.write(f"- Score range: {min([score for _, score in recommendations]):.3f} - {max([score for _, score in recommendations]):.3f}")
                        
                        # Display recommendations with explanations
                        for i, (movie_id, score) in enumerate(recommendations):
                            # Find movie title
                            movie_idx = recommender.movie_ids.index(movie_id)
                            title = recommender.titles[movie_idx]
                            
                            # Get explanation
                            explanation = explanations.get(movie_id, {})
                            
                            # Create expander for each recommendation
                            with st.expander(f"{i+1}. {title} (Score: {score:.3f})", expanded=True):
                                col1, col2 = st.columns([1, 2])
                                
                                with col1:
                                    poster = fetch_poster(title)
                                    st.image(poster, width=150)
                                
                                with col2:
                                    st.write(f"**{title}**")
                                    st.write(f"**Hybrid Score:** {score:.3f}")
                                    
                                    # Show explanation
                                    if explanation:
                                        primary_reason = explanation.get('primary_reason', 'unknown')
                                        reason_detail = explanation.get('reason_detail', 'No explanation available')
                                        
                                        st.write("**Why this movie is recommended:**")
                                        if primary_reason == "collaborative":
                                            st.info(f"🤝 **Collaborative Filtering:** {reason_detail}")
                                        elif primary_reason == "content-based":
                                            st.info(f"🎭 **Content-Based Filtering:** {reason_detail}")
                                        elif primary_reason == "balanced":
                                            st.info(f"🔗 **Balanced Approach:** {reason_detail}")
                                        
                                        # Show contribution breakdown
                                        svd_contrib = explanation.get('svd_contribution', 0)
                                        bert_contrib = explanation.get('bert_contribution', 0)
                                        
                                        st.write("**Score Breakdown:**")
                                        st.write(f"- SVD Contribution: {svd_contrib:.3f}")
                                        st.write(f"- BERT Contribution: {bert_contrib:.3f}")
                                
                                # Rating option
                                if st.button(f"Rate {title}", key=f"rate_hybrid_{i}"):
                                    rating = st.selectbox(f"Rate '{title}'", [1, 2, 3, 4, 5], key=f"rating_hybrid_{i}")
                                    if st.button("Save Rating", key=f"save_hybrid_{i}"):
                                        user_ratings[title] = rating
                                        save_user_ratings(user_ratings)
                                        st.success(f"Rating saved for {title}!")
                    else:
                        st.warning("No recommendations found.")
                        
                except Exception as e:
                    st.error(f"Error getting recommendations: {str(e)}")
    
    else:  # Browse Movies
        st.header("🎬 Browse Movies")
        st.markdown("Explore the movie database")
        
        # Search
        search_term = st.text_input("Search movies:", "")
        if search_term:
            filtered_titles = [title for title in recommender.titles if search_term.lower() in title.lower()]
        else:
            filtered_titles = recommender.titles
        
        # Display movies
        st.subheader(f"Found {len(filtered_titles)} movies")
        
        # Pagination
        items_per_page = 12
        total_pages = (len(filtered_titles) + items_per_page - 1) // items_per_page
        page = st.selectbox("Page:", range(1, total_pages + 1)) - 1
        
        start_idx = page * items_per_page
        end_idx = min(start_idx + items_per_page, len(filtered_titles))
        
        page_titles = filtered_titles[start_idx:end_idx]
        
        # Display movies in grid
        cols = st.columns(4)
        for i, title in enumerate(page_titles):
            with cols[i % 4]:
                poster = fetch_poster(title)
                st.image(poster, width=150)
                st.write(f"**{title}**")
                
                # Get movie details
                movie_idx = recommender.titles.index(title)
                movie_id = recommender.movie_ids[movie_idx]
                movie_data = recommender.movies_df.iloc[movie_idx]
                
                if pd.notnull(movie_data.get('vote_average')):
                    st.write(f"⭐ {movie_data['vote_average']:.1f}/10")
    
    # User ratings section
    if user_ratings:
        st.sidebar.markdown("---")
        st.sidebar.subheader("📊 Your Ratings")
        
        for movie, rating in list(user_ratings.items())[:10]:  # Show first 10
            col1, col2 = st.sidebar.columns([3, 1])
            with col1:
                st.write(f"**{movie}**")
            with col2:
                st.write(f"⭐ {rating}/5")
        
        if len(user_ratings) > 10:
            st.sidebar.write(f"... and {len(user_ratings) - 10} more")
        
        if st.sidebar.button("Clear All Ratings"):
            user_ratings.clear()
            save_user_ratings(user_ratings)
            st.rerun()
    
    # Model information
    st.sidebar.markdown("---")
    st.sidebar.subheader("🤖 Model Info")
    st.sidebar.write(f"**Movies:** {len(recommender.movies_df)}")
    st.sidebar.write(f"**BERT Embeddings:** {recommender.bert_embeddings.shape}")
    st.sidebar.write(f"**SVD Factors:** {recommender.svd_model.n_factors}")

if __name__ == "__main__":
    main() 