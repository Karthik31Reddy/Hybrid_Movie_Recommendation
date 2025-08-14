# Hybrid_Movie_Recommendation
# 🎬 Movie Recommendation System

A comprehensive movie recommendation system that combines **SVD (Collaborative Filtering)** and **BERT embeddings (Content-Based Filtering)** to provide accurate and diverse movie recommendations.

## 🎯 Features

### **SVD (Singular Value Decomposition)**

- **Collaborative Filtering**: Learns from user behavior patterns
- **Matrix Factorization**: Decomposes user-item rating matrix
- **Latent Factors**: Captures hidden relationships between users and movies
- **Personalization**: Provides user-specific recommendations

### **BERT Embeddings**

- **Content-Based Filtering**: Understands movie content semantics
- **Text Understanding**: Processes titles, plots, genres, cast, and crew
- **Semantic Similarity**: Finds movies with similar content
- **Cold-Start Solution**: Works for new movies without ratings

### **Hybrid Approach**

- **Combines Both Methods**: SVD + BERT for better recommendations
- **Configurable Weights**: Adjust SVD vs BERT importance
- **Diverse Recommendations**: Mixes different similarity ranges
- **User-Friendly Interface**: Beautiful Streamlit web app

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Data

Make sure you have the TMDB dataset files:

- `tmdb_5000_movies.csv`
- `tmdb_5000_credits.csv`

### 3. Train Models

```bash
python train_models.py
```

This will create:

- `processed_movie_data.pkl` - Cleaned movie data
- `bert_embeddings.pkl` - BERT embeddings for all movies
- `svd_model.pkl` - Trained SVD model

### 4. Run the App

```bash
streamlit run app.py
```

## 📊 System Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   TMDB Dataset  │    │  Data Processor │    │  Cleaned Data   │
│                 │───▶│                 │───▶│                 │
│ - Movies CSV    │    │ - Text Cleaning │    │ - Text Features │
│ - Credits CSV   │    │ - Genre Extract │    │ - Movie IDs     │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                         │
                                                         ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  BERT Model     │    │ BERT Embeddings │    │ Content-Based   │
│                 │◀───│ Generator       │◀───│ Recommendations  │
│ - Text Encoder  │    │ - 384-dim Vec   │    │ - Similar Movies│
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                         │
                                                         ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  SVD Model      │    │ Collaborative   │    │ Hybrid          │
│                 │◀───│ Filtering       │◀───│ Recommender     │
│ - Matrix Fact   │    │ - User Patterns │    │ - Combined Alg  │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                         │
                                                         ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Streamlit App  │    │ User Interface  │    │ Movie Posters   │
│                 │◀───│ - Web Dashboard │◀───│ - TMDB API      │
│ - Interactive   │    │ - Real-time     │    │ - Visual Appeal │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 🎭 Recommendation Types

### **1. Movie-based (BERT)**

- **Content-Based Filtering**: Find similar movies based on content
- **BERT Embeddings**: Uses semantic understanding of movie features
- **Diverse Results**: Mixes different similarity ranges for variety
- **No User Data Required**: Works for any movie in the database

### **2. Collaborative (SVD)**

- **User-Based Filtering**: Recommendations based on user behavior
- **SVD Algorithm**: Matrix factorization for latent factor discovery
- **Personalization**: Different recommendations for different users
- **Rating Predictions**: Predicts how much a user would rate a movie

### **3. Hybrid (SVD + BERT)**

- **Best of Both Worlds**: Combines collaborative and content-based
- **Configurable Weights**: Adjust SVD vs BERT importance
- **Balanced Results**: Personalization + content similarity
- **Flexible Approach**: Adapts to different use cases

### **4. Browse Movies**

- **Database Explorer**: Browse all movies in the database
- **Search Functionality**: Find specific movies by title
- **Movie Details**: View ratings, posters, and information
- **Pagination**: Navigate through large movie collections

## 🔧 Technical Details

### **SVD Implementation**

```python
# Matrix Factorization: R ≈ U Σ V^T
# Where:
# - U: User latent features
# - Σ: Singular values (importance)
# - V^T: Movie latent features

svd_model = SVD(
    n_factors=50,      # Number of latent factors
    n_epochs=20,       # Training iterations
    lr_all=0.005,      # Learning rate
    reg_all=0.02       # Regularization
)
```

### **BERT Embeddings**

```python
# Text Features: Title + Overview + Genres + Cast + Crew
# BERT Model: all-MiniLM-L6-v2 (384 dimensions)
# Similarity: Cosine similarity between embeddings

embeddings = model.encode(text_features)
similarity = cosine_similarity(embedding1, embedding2)
```

### **Hybrid Combination**

```python
# Hybrid Score = α × SVD_Score + β × BERT_Score
# Where α + β = 1 (configurable weights)

hybrid_score = svd_weight * svd_score + bert_weight * bert_score
```

## 📈 Performance Metrics

### **SVD Model Performance**

- **RMSE**: Root Mean Square Error (lower is better)
- **MAE**: Mean Absolute Error (lower is better)
- **Cross-Validation**: 5-fold CV for robust evaluation

### **BERT Embeddings**

- **384-dimensional vectors**: Rich semantic representation
- **Cosine similarity**: Measures content similarity
- **Diversity algorithm**: Ensures varied recommendations

### **Hybrid System**

- **Configurable weights**: Balance between methods
- **Diverse sampling**: Mixes different similarity ranges
- **User ratings**: Persistent rating system

## 🎨 User Interface Features

### **Interactive Dashboard**

- **Real-time Recommendations**: Instant results
- **Movie Posters**: Visual appeal with TMDB API
- **Rating System**: Save and manage user ratings
- **Parameter Controls**: Adjust recommendation settings

### **Visual Elements**

- **Movie Grids**: Beautiful poster displays
- **Similarity Scores**: Show recommendation confidence
- **User Ratings**: Track personal preferences
- **Model Information**: Display system statistics

## 🛠️ Customization

### **Adjusting Weights**

```python
# In hybrid_recommender.py
recommender = HybridRecommender(
    svd_weight=0.4,    # Collaborative filtering weight
    bert_weight=0.6    # Content-based weight
)
```

### **Model Parameters**

```python
# SVD parameters in svd_model.py
svd_trainer = SVDModelTrainer(
    n_factors=50,      # Increase for more complex patterns
    n_epochs=20,       # More epochs for better training
    lr_all=0.005,      # Learning rate
    reg_all=0.02       # Regularization
)
```

### **BERT Model**

```python
# BERT model selection in bert_embeddings.py
bert_generator = BERTEmbeddingsGenerator(
    model_name='all-MiniLM-L6-v2'  # Fast and accurate
)
```

## 🚀 Deployment

### **Local Development**

```bash
# Install dependencies
pip install -r requirements.txt

# Train models
python train_models.py

# Run app
streamlit run app.py
```

### **Cloud Deployment**

```bash
# For Streamlit Cloud
# 1. Push to GitHub
# 2. Connect to Streamlit Cloud
# 3. Deploy automatically
```

## 📝 File Structure

```
movie-recommendation-system/
├── app.py                 # Main Streamlit application
├── data_processor.py      # Data cleaning and preprocessing
├── bert_embeddings.py     # BERT embeddings generation
├── svd_model.py          # SVD model training
├── hybrid_recommender.py  # Hybrid recommendation system
├── train_models.py       # Complete training pipeline
├── requirements.txt      # Python dependencies
├── README.md            # This file
├── tmdb_5000_movies.csv # Movie data
├── tmdb_5000_credits.csv # Credits data
└── *.pkl                # Generated model files
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **TMDB**: For providing the movie dataset
- **Hugging Face**: For BERT models and transformers
- **Surprise**: For collaborative filtering algorithms
- **Streamlit**: For the web application framework

---

**🎬 Enjoy discovering new movies with AI-powered recommendations!**
