import pickle
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error
import math

class HybridRecommender:
    def __init__(self, svd_weight=0.4, bert_weight=0.6):
        """
        Initialize hybrid recommender
        svd_weight: Weight for SVD (collaborative filtering) recommendations
        bert_weight: Weight for BERT (content-based) recommendations
        """
        self.svd_weight = svd_weight
        self.bert_weight = bert_weight
        self.svd_model = None
        self.bert_embeddings = None
        self.movies_df = None
        self.movie_ids = None
        self.titles = None
        
    def load_models(self, svd_file='svd_model.pkl', bert_file='bert_embeddings.pkl', 
                   data_file='processed_movie_data.pkl'):
        """Load trained models and data"""
        print("Loading models and data...")
        
        # Load SVD model
        with open(svd_file, 'rb') as f:
            svd_data = pickle.load(f)
            self.svd_model = svd_data['model']
        
        # Load BERT embeddings
        with open(bert_file, 'rb') as f:
            bert_data = pickle.load(f)
            self.bert_embeddings = bert_data['embeddings']
        
        # Load movie data
        with open(data_file, 'rb') as f:
            data = pickle.load(f)
            self.movies_df = data['movies']
            self.movie_ids = data['movie_ids']
            self.titles = data['titles']
        
        print(f"Loaded {len(self.movies_df)} movies")
        print(f"BERT embeddings shape: {self.bert_embeddings.shape}")
        
    def get_svd_recommendations(self, user_id, top_k=10):
        """Get SVD-based collaborative filtering recommendations"""
        if self.svd_model is None:
            raise ValueError("SVD model not loaded")
        
        predictions = []
        for movie_id in self.movie_ids:
            pred = self.svd_model.predict(user_id, movie_id)
            predictions.append((movie_id, pred.est))
        
        # Sort by predicted rating
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:top_k]
    
    def get_bert_recommendations(self, movie_title, top_k=10):
        """Get BERT-based content filtering recommendations"""
        if self.bert_embeddings is None:
            raise ValueError("BERT embeddings not loaded")
        
        # Find movie index
        movie_idx = None
        for i, title in enumerate(self.titles):
            if title.lower() == movie_title.lower():
                movie_idx = i
                break
        
        if movie_idx is None:
            raise ValueError(f"Movie '{movie_title}' not found in database")
        
        # Calculate similarities
        movie_embedding = self.bert_embeddings[movie_idx].reshape(1, -1)
        similarities = cosine_similarity(movie_embedding, self.bert_embeddings).flatten()
        
        # Get top similar movies (excluding the movie itself)
        similar_indices = np.argsort(similarities)[::-1][1:top_k+1]
        
        recommendations = []
        for idx in similar_indices:
            movie_id = self.movie_ids[idx]
            similarity = similarities[idx]
            recommendations.append((movie_id, similarity))
        
        return recommendations
    
    def get_hybrid_recommendations(self, user_id, movie_title, top_k=10):
        """Get hybrid recommendations combining SVD and BERT"""
        print(f"Getting hybrid recommendations for user {user_id} and movie '{movie_title}'...")
        
        # Get SVD recommendations
        svd_recs = self.get_svd_recommendations(user_id, top_k=top_k*3)
        
        # Get BERT recommendations
        try:
            bert_recs = self.get_bert_recommendations(movie_title, top_k=top_k*3)
        except ValueError as e:
            print(f"Warning: {e}. Using only SVD recommendations.")
            bert_recs = []
        
        # Create hybrid scores by combining both methods
        hybrid_scores = {}
        svd_contributions = {}
        bert_contributions = {}
        
        # Add SVD scores (normalized to 0-1 range)
        if svd_recs:
            svd_scores = [score for _, score in svd_recs]
            svd_min, svd_max = min(svd_scores), max(svd_scores)
            svd_range = svd_max - svd_min if svd_max != svd_min else 1
            
            for movie_id, svd_score in svd_recs:
                normalized_svd = (svd_score - svd_min) / svd_range
                hybrid_scores[movie_id] = self.svd_weight * normalized_svd
                svd_contributions[movie_id] = normalized_svd
                bert_contributions[movie_id] = 0.0
        
        # Add BERT scores (already normalized 0-1)
        for movie_id, bert_score in bert_recs:
            if movie_id in hybrid_scores:
                hybrid_scores[movie_id] += self.bert_weight * bert_score
                bert_contributions[movie_id] = bert_score
            else:
                hybrid_scores[movie_id] = self.bert_weight * bert_score
                svd_contributions[movie_id] = 0.0
                bert_contributions[movie_id] = bert_score
        
        # Sort by hybrid score
        sorted_recs = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Create explanations for each recommendation
        explanations = {}
        for movie_id, hybrid_score in sorted_recs[:top_k]:
            svd_contrib = svd_contributions.get(movie_id, 0.0)
            bert_contrib = bert_contributions.get(movie_id, 0.0)
            
            # Find movie title
            movie_idx = self.movie_ids.index(movie_id)
            title = self.titles[movie_idx]
            
            # Create explanation
            explanation = self._create_hybrid_explanation(
                title, hybrid_score, svd_contrib, bert_contrib, 
                self.svd_weight, self.bert_weight, user_id, movie_title
            )
            explanations[movie_id] = explanation
        
        return sorted_recs[:top_k], explanations
    
    def _create_hybrid_explanation(self, movie_title, hybrid_score, svd_contrib, bert_contrib, 
                                  svd_weight, bert_weight, user_id, reference_movie):
        """Create explanation for hybrid recommendation"""
        
        # Determine primary reason
        svd_score = svd_contrib * svd_weight
        bert_score = bert_contrib * bert_weight
        
        if svd_score > bert_score:
            primary_reason = "collaborative"
            if svd_contrib > 0.7:
                reason_detail = f"User {user_id} has similar preferences to users who highly rated this movie"
            elif svd_contrib > 0.4:
                reason_detail = f"User {user_id} is predicted to enjoy this movie based on rating patterns"
            else:
                reason_detail = f"User {user_id} might like this movie based on collaborative filtering"
        elif bert_score > svd_score:
            primary_reason = "content-based"
            if bert_contrib > 0.7:
                reason_detail = f"This movie is very similar to '{reference_movie}' in content and themes"
            elif bert_contrib > 0.4:
                reason_detail = f"This movie shares similar content features with '{reference_movie}'"
            else:
                reason_detail = f"This movie has some content similarity to '{reference_movie}'"
        else:
            primary_reason = "balanced"
            reason_detail = f"Combines both user preferences and content similarity to '{reference_movie}'"
        
        # Create detailed explanation
        explanation = {
            'movie_title': movie_title,
            'hybrid_score': hybrid_score,
            'svd_contribution': svd_score,
            'bert_contribution': bert_score,
            'primary_reason': primary_reason,
            'reason_detail': reason_detail,
            'svd_weight': svd_weight,
            'bert_weight': bert_weight,
            'user_id': user_id,
            'reference_movie': reference_movie
        }
        
        return explanation
    
    def get_movie_based_recommendations(self, movie_title, top_k=10, content_weight=0.7):
        """Get movie-based recommendations using content similarity with diversity"""
        if self.bert_embeddings is None:
            raise ValueError("BERT embeddings not loaded")
        
        # Find movie index
        movie_idx = None
        for i, title in enumerate(self.titles):
            if title.lower() == movie_title.lower():
                movie_idx = i
                break
        
        if movie_idx is None:
            raise ValueError(f"Movie '{movie_title}' not found in database")
        
        # Calculate content similarities
        movie_embedding = self.bert_embeddings[movie_idx].reshape(1, -1)
        content_sims = cosine_similarity(movie_embedding, self.bert_embeddings).flatten()
        
        # Get top similar movies with similarity threshold
        top_indices = np.argsort(content_sims)[::-1]
        # Filter out the movie itself and apply similarity threshold
        filtered_indices = [i for i in top_indices if i != movie_idx and content_sims[i] >= 0.3]
        
        if len(filtered_indices) < top_k:
            # If not enough movies meet threshold, lower it slightly
            filtered_indices = [i for i in top_indices if i != movie_idx and content_sims[i] >= 0.2]
        
        # Create diverse recommendations using different strategies
        if len(filtered_indices) >= top_k:
            # Strategy 1: Top similar movies (50%)
            n_top = max(1, int(top_k * 0.5))
            top_similar = filtered_indices[:n_top]
            
            # Strategy 2: Middle range movies for diversity (30%)
            middle_start = len(filtered_indices) // 4
            middle_end = 3 * len(filtered_indices) // 4
            middle_range = filtered_indices[middle_start:middle_end]
            
            # Strategy 3: Lower range movies for more diversity (20%)
            lower_range = filtered_indices[middle_end:]
            
            # Combine with randomization
            final_indices = list(top_similar)
            
            if middle_range and len(final_indices) < top_k:
                np.random.seed(hash(movie_title) % 1000)
                n_middle = min(top_k - len(final_indices), len(middle_range))
                if n_middle > 0:
                    middle_sample = np.random.choice(middle_range, size=n_middle, replace=False)
                    final_indices.extend(list(middle_sample))
            
            if lower_range and len(final_indices) < top_k:
                np.random.seed(hash(movie_title) % 1000 + 1)
                n_lower = min(top_k - len(final_indices), len(lower_range))
                if n_lower > 0:
                    lower_sample = np.random.choice(lower_range, size=n_lower, replace=False)
                    final_indices.extend(list(lower_sample))
            
            top_indices = final_indices[:top_k]
        else:
            top_indices = filtered_indices[:top_k]
        
        # Get movie details
        recommendations = []
        for idx in top_indices:
            movie_id = self.movie_ids[idx]
            title = self.titles[idx]
            similarity = content_sims[idx]
            recommendations.append({
                'movie_id': movie_id,
                'title': title,
                'similarity': similarity
            })
        
        return recommendations
    
    def get_diverse_content_recommendations(self, movie_title, top_k=10):
        """Get diverse content-based recommendations using multiple strategies"""
        if self.bert_embeddings is None:
            raise ValueError("BERT embeddings not loaded")
        
        # Find movie index
        movie_idx = None
        for i, title in enumerate(self.titles):
            if title.lower() == movie_title.lower():
                movie_idx = i
                break
        
        if movie_idx is None:
            raise ValueError(f"Movie '{movie_title}' not found in database")
        
        # Calculate content similarities
        movie_embedding = self.bert_embeddings[movie_idx].reshape(1, -1)
        content_sims = cosine_similarity(movie_embedding, self.bert_embeddings).flatten()
        
        # Get candidates from different similarity ranges with threshold
        all_candidates = np.argsort(content_sims)[::-1]
        all_candidates = [i for i in all_candidates if i != movie_idx and content_sims[i] >= 0.3]
        
        if len(all_candidates) < top_k:
            # Lower threshold if not enough candidates
            all_candidates = [i for i in np.argsort(content_sims)[::-1] if i != movie_idx and content_sims[i] >= 0.2]
        
        # Strategy 1: High similarity movies (top 40%)
        high_sim_count = max(1, int(top_k * 0.4))
        high_sim_indices = all_candidates[:high_sim_count]
        
        # Strategy 2: Medium similarity movies (middle 40%)
        mid_start = len(all_candidates) // 4
        mid_end = 3 * len(all_candidates) // 4
        mid_sim_indices = all_candidates[mid_start:mid_end]
        
        # Strategy 3: Lower similarity movies (bottom 20%)
        low_sim_indices = all_candidates[mid_end:]
        
        # Combine strategies with randomization
        final_indices = list(high_sim_indices)
        
        # Add medium similarity movies
        if mid_sim_indices and len(final_indices) < top_k:
            np.random.seed(hash(movie_title) % 1000)
            mid_count = min(top_k - len(final_indices), len(mid_sim_indices))
            if mid_count > 0:
                mid_sample = np.random.choice(mid_sim_indices, size=mid_count, replace=False)
                final_indices.extend(list(mid_sample))
        
        # Add lower similarity movies
        if low_sim_indices and len(final_indices) < top_k:
            np.random.seed(hash(movie_title) % 1000 + 1)
            low_count = min(top_k - len(final_indices), len(low_sim_indices))
            if low_count > 0:
                low_sample = np.random.choice(low_sim_indices, size=low_count, replace=False)
                final_indices.extend(list(low_sample))
        
        # Get movie details
        recommendations = []
        for idx in final_indices[:top_k]:
            movie_id = self.movie_ids[idx]
            title = self.titles[idx]
            similarity = content_sims[idx]
            recommendations.append({
                'movie_id': movie_id,
                'title': title,
                'similarity': similarity
            })
        
        return recommendations
    
    def evaluate_recommendations(self, user_ratings, test_ratings):
        """Evaluate recommendation quality"""
        if not user_ratings or len(user_ratings) < 2:
            return None, None, None
        
        actual, predicted, correct = [], [], 0
        
        for movie_id, actual_rating in test_ratings.items():
            if movie_id in self.movie_ids:
                # Get predicted rating from SVD
                pred_rating = self.svd_model.predict(1, movie_id).est
                actual.append(actual_rating)
                predicted.append(pred_rating)
                correct += int((actual_rating >= 3) == (pred_rating >= 3))
        
        if len(actual) > 0:
            rmse = math.sqrt(mean_squared_error(actual, predicted))
            accuracy = correct / len(actual)
            avg_diff = np.mean(np.abs(np.array(actual) - np.array(predicted)))
            return rmse, accuracy, avg_diff
        
        return None, None, None

def create_hybrid_recommender():
    """Create and load hybrid recommender"""
    recommender = HybridRecommender(svd_weight=0.4, bert_weight=0.6)
    recommender.load_models()
    return recommender

if __name__ == "__main__":
    recommender = create_hybrid_recommender()
    print("Hybrid recommender created successfully") 