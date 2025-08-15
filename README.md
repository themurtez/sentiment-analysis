# Social Media Sentiment Analysis

A deep learning-based sentiment analysis system for social media content, capable of classifying text into positive, negative, or neutral sentiment.

## Features

- Preprocesses and cleans social media text (handles emojis, mentions, URLs, etc.)
- Fine-tuned BERT model for sentiment classification
- REST API for easy integration
- Interactive command-line interface
- Model evaluation and visualization

## Project Structure

```
sentiment_analysis/
├── api/                    # Flask API implementation
│   └── app.py
├── data/                   # Dataset storage
├── models/                 # Trained models
├── notebooks/              # Jupyter notebooks for exploration
└── src/                    # Source code
    ├── preprocess.py       # Text preprocessing utilities
    ├── train.py            # Model training script
    └── predict.py          # Prediction and evaluation
```

## Setup

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd sentiment_analysis
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Download the dataset:
   - Download the [Sentiment140 dataset](http://help.sentiment140.com/for-students/)
   - Place the training data in `data/sentiment140/training.1600000.processed.noemoticon.csv`

## Usage

### Training the Model

```bash
python src/train.py
```

### Interactive Prediction

```bash
python src/predict.py
```

### Running the API

```bash
python api/app.py
```

Then send POST requests to `http://localhost:5000/analyze` with JSON body:
```json
{
    "text": "I love this product! It's amazing!"
}
```

## Model Architecture

The model uses a fine-tuned BERT architecture:
- BERT base uncased as the base model
- Additional dense layers for classification
- Dropout for regularization
- Softmax output for 3-class classification

## Training

The model is trained on the Sentiment140 dataset, which contains 1.6 million tweets with sentiment labels (positive, negative, neutral).

## API Endpoints

- `POST /analyze` - Analyze text sentiment
- `GET /health` - Health check endpoint

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
