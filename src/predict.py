import os
import json
import numpy as np
import tensorflow as tf
from preprocess import TextPreprocessor

class SentimentAnalyzer:
    def __init__(self, model_path='../models/sentiment_model'):
        """Initialize the sentiment analyzer"""
        self.model = tf.keras.models.load_model(model_path, 
                                             custom_objects={'KerasLayer': tf.keras.layers.Layer})
        self.preprocessor = TextPreprocessor()
        
        # Load label map
        with open(os.path.join(model_path, 'label_map.json'), 'r') as f:
            self.label_map = json.load(f)
        self.idx_to_label = {int(k): v for k, v in self.label_map.items()}
    
    def predict_sentiment(self, text):
        """Predict sentiment of the input text"""
        # Preprocess the text
        cleaned_text = self.preprocessor.clean_text(text)
        
        # Make prediction
        predictions = self.model.predict([cleaned_text])
        predicted_class = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        
        return {
            'sentiment': self.idx_to_label[predicted_class],
            'confidence': float(confidence),
            'probabilities': {
                'negative': float(predictions[0][0]),
                'neutral': float(predictions[0][1]),
                'positive': float(predictions[0][2])
            },
            'original_text': text,
            'cleaned_text': cleaned_text
        }

def analyze_text():
    """Interactive text analysis"""
    print("Loading sentiment analysis model...")
    analyzer = SentimentAnalyzer()
    
    print("\nEnter text to analyze (or 'quit' to exit):")
    while True:
        text = input("\n> ")
        if text.lower() in ['quit', 'exit', 'q']:
            break
            
        if not text.strip():
            continue
            
        result = analyzer.predict_sentiment(text)
        print("\n" + "="*50)
        print(f"Text: {result['original_text']}")
        print(f"Sentiment: {result['sentiment'].upper()} (Confidence: {result['confidence']:.2f})")
        print("-"*30)
        print("Probabilities:")
        for sentiment, prob in result['probabilities'].items():
            print(f"  {sentiment.capitalize()}: {prob:.4f}")
        print("="*50 + "\n")

if __name__ == '__main__':
    analyze_text()
