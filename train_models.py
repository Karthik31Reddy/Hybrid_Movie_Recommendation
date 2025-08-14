#!/usr/bin/env python3
"""
Movie Recommendation System - Model Training Script
This script trains all the models needed for the recommendation system.
"""

import os

from datetime import datetime

def main():
    print("🎬 Movie Recommendation System - Model Training")
    print("=" * 50)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Check if data files exist
    required_files = ['tmdb_5000_movies.csv', 'tmdb_5000_credits.csv']
    missing_files = [f for f in required_files if not os.path.exists(f)]
    
    if missing_files:
        print("❌ Missing required data files:")
        for f in missing_files:
            print(f"   - {f}")
        print("\nPlease download the TMDB dataset files first.")
        return
    
    # Step 1: Data Processing
    print("📊 Step 1: Processing movie data...")
    try:
        from data_processor import MovieDataProcessor
        processor = MovieDataProcessor()
        movies_df = processor.process_data()
        print("✅ Data processing completed!")
    except Exception as e:
        print(f"❌ Error in data processing: {e}")
        return
    
    # Step 2: Create BERT Embeddings
    print("\n🧠 Step 2: Creating BERT embeddings...")
    try:
        from bert_embeddings import create_bert_embeddings
        bert_generator = create_bert_embeddings()
        print("✅ BERT embeddings created!")
    except Exception as e:
        print(f"❌ Error creating BERT embeddings: {e}")
        return
    
    # Step 3: Train SVD Model
    print("\n🔢 Step 3: Training SVD model...")
    try:
        from svd_model import create_svd_model
        svd_trainer = create_svd_model()
        print("✅ SVD model trained!")
    except Exception as e:
        print(f"❌ Error training SVD model: {e}")
        return
    
    # Step 4: Test Hybrid Recommender
    print("\n🔗 Step 4: Testing hybrid recommender...")
    try:
        from hybrid_recommender import create_hybrid_recommender
        recommender = create_hybrid_recommender()
        print("✅ Hybrid recommender created!")
    except Exception as e:
        print(f"❌ Error creating hybrid recommender: {e}")
        return
    
    # Summary
    print("\n" + "=" * 50)
    print("🎉 All models trained successfully!")
    print(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    print("📁 Generated files:")
    print("   - processed_movie_data.pkl")
    print("   - bert_embeddings.pkl")
    print("   - svd_model.pkl")
    print()
    print("🚀 You can now run the Streamlit app:")
    print("   streamlit run app.py")
    print()

if __name__ == "__main__":
    main() 