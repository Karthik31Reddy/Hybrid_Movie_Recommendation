import pickle
import numpy as np
import pandas as pd
from surprise import SVD, Dataset, Reader, accuracy
from surprise.model_selection import train_test_split, cross_validate
import warnings
warnings.filterwarnings('ignore')

class SVDModelTrainer:
    def __init__(self, n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.02):
        """
        Initialize SVD model trainer
        n_factors: Number of latent factors
        n_epochs: Number of training epochs
        lr_all: Learning rate
        reg_all: Regularization parameter
        """
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr_all = lr_all
        self.reg_all = reg_all
        self.model = None
        self.trainset = None
        self.testset = None
        
    def create_svd_model(self):
        """Create SVD model with specified parameters"""
        self.model = SVD(
            n_factors=self.n_factors,
            n_epochs=self.n_epochs,
            lr_all=self.lr_all,
            reg_all=self.reg_all,
            random_state=42
        )
        print(f"SVD model created with {self.n_factors} factors")
        return self.model
    
    def prepare_data(self, ratings_df):
        """Prepare data for Surprise library"""
        print("Preparing data for SVD training...")
        
        # Create reader
        reader = Reader(rating_scale=(1, 5))
        
        # Load data
        data = Dataset.load_from_df(ratings_df[['user_id', 'movie_id', 'rating']], reader)
        
        # Split data
        self.trainset, self.testset = train_test_split(data, test_size=0.2, random_state=42)
        
        print(f"Training set size: {self.trainset.n_ratings}")
        print(f"Test set size: {len(self.testset)}")
        
        return data
    
    def train_model(self, ratings_df):
        """Train SVD model"""
        print("Training SVD model...")
        
        # Create model
        self.create_svd_model()
        
        # Prepare data
        data = self.prepare_data(ratings_df)
        
        # Train model
        self.model.fit(self.trainset)
        
        # Evaluate model
        predictions = self.model.test(self.testset)
        rmse = accuracy.rmse(predictions)
        mae = accuracy.mae(predictions)
        
        print(f"Training completed!")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        
        return self.model
    
    def cross_validate_model(self, ratings_df, cv=5):
        """Cross-validate SVD model"""
        print("Cross-validating SVD model...")
        
        # Prepare data
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(ratings_df[['user_id', 'movie_id', 'rating']], reader)
        
        # Create model
        self.create_svd_model()
        
        # Cross-validate
        cv_results = cross_validate(self.model, data, measures=['RMSE', 'MAE'], cv=cv, verbose=True)
        
        print(f"Cross-validation results:")
        print(f"RMSE: {cv_results['test_rmse'].mean():.4f} (+/- {cv_results['test_rmse'].std() * 2:.4f})")
        print(f"MAE: {cv_results['test_mae'].mean():.4f} (+/- {cv_results['test_mae'].std() * 2:.4f})")
        
        return cv_results
    
    def predict_rating(self, user_id, movie_id):
        """Predict rating for a user-movie pair"""
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        prediction = self.model.predict(user_id, movie_id)
        return prediction.est
    
    def get_top_recommendations(self, user_id, movie_ids, top_k=10):
        """Get top recommendations for a user"""
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        predictions = []
        for movie_id in movie_ids:
            pred = self.model.predict(user_id, movie_id)
            predictions.append((movie_id, pred.est))
        
        # Sort by predicted rating
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        return predictions[:top_k]
    
    def save_model(self, filename='svd_model.pkl'):
        """Save trained SVD model"""
        print(f"Saving SVD model to {filename}...")
        
        data = {
            'model': self.model,
            'n_factors': self.n_factors,
            'n_epochs': self.n_epochs,
            'lr_all': self.lr_all,
            'reg_all': self.reg_all
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(data, f)
        
        print("SVD model saved successfully")
    
    def load_model(self, filename='svd_model.pkl'):
        """Load trained SVD model"""
        print(f"Loading SVD model from {filename}...")
        
        with open(filename, 'rb') as f:
            data = pickle.load(f)
        
        self.model = data['model']
        self.n_factors = data['n_factors']
        self.n_epochs = data['n_epochs']
        self.lr_all = data['lr_all']
        self.reg_all = data['reg_all']
        
        print("SVD model loaded successfully")
        return self.model

def create_svd_model():
    """Create and train SVD model"""
    # Load processed data
    print("Loading processed movie data...")
    with open('processed_movie_data.pkl', 'rb') as f:
        data = pickle.load(f)
    
    # Create synthetic ratings
    from data_processor import MovieDataProcessor
    processor = MovieDataProcessor()
    processor.movies_df = data['movies']
    ratings_df = processor.create_synthetic_ratings(num_users=2000, sparsity=0.98)
    
    # Train SVD model
    svd_trainer = SVDModelTrainer(n_factors=50, n_epochs=20)
    model = svd_trainer.train_model(ratings_df)
    
    # Save model
    svd_trainer.save_model()
    
    print("SVD model creation completed")
    return svd_trainer

if __name__ == "__main__":
    svd_trainer = create_svd_model() 