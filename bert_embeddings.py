import pickle
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

class BERTEmbeddingsGenerator:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        """
        Initialize BERT embeddings generator
        model_name: Pre-trained BERT model to use
        """
        self.model_name = model_name
        self.model = None
        self.embeddings = None
        self.text_features = None
        
    def load_model(self):
        """Load the BERT model"""
        print(f"Loading BERT model: {self.model_name}")
        try:
            self.model = SentenceTransformer(self.model_name)
            print("BERT model loaded successfully")
        except Exception as e:
            print(f"Error loading BERT model: {e}")
            # Fallback to a simpler model
            self.model = SentenceTransformer('paraphrase-MiniLM-L3-v2')
            print("Using fallback BERT model")
    
    def generate_embeddings(self, text_features, batch_size=32):
        """Generate BERT embeddings for text features"""
        if self.model is None:
            self.load_model()
        
        print("Generating BERT embeddings...")
        
        # Clean text features
        cleaned_texts = []
        for text in text_features:
            if pd.isna(text) or text == '':
                cleaned_texts.append("Unknown movie")
            else:
                # Clean and truncate text
                cleaned_text = str(text).strip()
                if len(cleaned_text) > 512:  # BERT token limit
                    cleaned_text = cleaned_text[:512]
                cleaned_texts.append(cleaned_text)
        
        # Generate embeddings in batches
        embeddings = []
        for i in range(0, len(cleaned_texts), batch_size):
            batch_texts = cleaned_texts[i:i + batch_size]
            batch_embeddings = self.model.encode(batch_texts, 
                                               convert_to_tensor=True,
                                               show_progress_bar=False)
            embeddings.extend(batch_embeddings.cpu().numpy())
            
            if (i + batch_size) % (batch_size * 10) == 0:
                print(f"Processed {i + batch_size}/{len(cleaned_texts)} texts")
        
        self.embeddings = np.array(embeddings)
        self.text_features = cleaned_texts
        
        print(f"Generated embeddings shape: {self.embeddings.shape}")
        return self.embeddings
    
    def find_similar_movies(self, movie_idx, top_k=10):
        """Find similar movies using BERT embeddings"""
        if self.embeddings is None:
            raise ValueError("Embeddings not generated yet")
        
        # Calculate cosine similarity
        movie_embedding = self.embeddings[movie_idx].reshape(1, -1)
        similarities = cosine_similarity(movie_embedding, self.embeddings).flatten()
        
        # Get top similar movies (excluding the movie itself)
        similar_indices = np.argsort(similarities)[::-1][1:top_k+1]
        
        return similar_indices, similarities[similar_indices]
    
    def save_embeddings(self, filename='bert_embeddings.pkl'):
        """Save BERT embeddings"""
        print(f"Saving BERT embeddings to {filename}...")
        
        data = {
            'embeddings': self.embeddings,
            'text_features': self.text_features,
            'model_name': self.model_name
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(data, f)
        
        print("BERT embeddings saved successfully")
    
    def load_embeddings(self, filename='bert_embeddings.pkl'):
        """Load BERT embeddings"""
        print(f"Loading BERT embeddings from {filename}...")
        
        with open(filename, 'rb') as f:
            data = pickle.load(f)
        
        self.embeddings = data['embeddings']
        self.text_features = data['text_features']
        self.model_name = data.get('model_name', self.model_name)
        
        print(f"Loaded embeddings shape: {self.embeddings.shape}")
        return self.embeddings

def create_bert_embeddings():
    """Create BERT embeddings for the movie dataset"""
    # Load processed data
    print("Loading processed movie data...")
    with open('processed_movie_data.pkl', 'rb') as f:
        data = pickle.load(f)
    
    text_features = data['text_features']
    
    # Generate BERT embeddings
    bert_generator = BERTEmbeddingsGenerator()
    embeddings = bert_generator.generate_embeddings(text_features)
    
    # Save embeddings
    bert_generator.save_embeddings()
    
    print("BERT embeddings creation completed")
    return bert_generator

if __name__ == "__main__":
    bert_generator = create_bert_embeddings() 