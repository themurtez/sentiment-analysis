import re
import emoji
import pandas as pd
import numpy as np
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import nltk

# Download required NLTK data
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

class TextPreprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
    def clean_text(self, text):
        """Clean and preprocess text data"""
        if not isinstance(text, str):
            return ""
            
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Convert emojis to text
        text = emoji.demojize(text, delimiters=(" ", " "))
        
        # Remove mentions and hashtags
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#', '', text)
        
        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Tokenization
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        tokens = [self.lemmatizer.lemmatize(word) for word in tokens 
                 if word not in self.stop_words and len(word) > 2]
        
        return ' '.join(tokens)

def load_and_preprocess_data(filepath):
    """Load and preprocess the dataset"""
    # Load the dataset
    df = pd.read_csv(filepath)
    
    # Initialize preprocessor
    preprocessor = TextPreprocessor()
    
    # Clean the text data
    df['cleaned_text'] = df['text'].apply(preprocessor.clean_text)
    
    # Map sentiment labels to numerical values
    if 'sentiment' in df.columns:
        df['label'] = df['sentiment'].map({'negative': 0, 'neutral': 1, 'positive': 2})
    
    return df[['text', 'cleaned_text', 'label']] if 'label' in df.columns else df[['text', 'cleaned_text']]
