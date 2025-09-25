# Plagiarism Detection Model - Development Notebook

# This notebook creates a complete plagiarism detection system with text and code similarity analysis.

## 1. Setup and Imports

 
import pandas as pd
import numpy as np
import re
import pickle
import os
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

# Text processing
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from sentence_transformers import SentenceTransformer

# Similarity and hashing
from datasketch import MinHash, MinHashLSH
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# File processing
import PyPDF2
import docx
from difflib import SequenceMatcher

# Download NLTK data
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')

print("All libraries imported successfully!")
  

## 2. Plagiarism Detection Class

 
class PlagiarismDetector:
    """Simple but effective plagiarism detection system"""

    def __init__(self):
        self.model = None
        self.stop_words = set(stopwords.words('english'))
        self.vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)

    def initialize(self):
        """Initialize the Sentence-BERT model"""
        print("Loading Sentence-BERT model...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        print("Model loaded successfully!")

    def preprocess_text(self, text: str) -> str:
        """Clean and preprocess text"""
        # Convert to lowercase
        text = text.lower()

        # Remove special characters
        text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()

        # Tokenize and remove stopwords
        tokens = word_tokenize(text)
        tokens = [token for token in tokens if token not in self.stop_words and len(token) > 2]

        return ' '.join(tokens)

    def create_shingles(self, text: str, k: int = 3) -> set:
        """Create k-shingles from text"""
        text = self.preprocess_text(text)
        words = text.split()

        if len(words) < k:
            return {text}

        shingles = set()
        for i in range(len(words) - k + 1):
            shingle = ' '.join(words[i:i + k])
            shingles.add(shingle)

        return shingles

    def jaccard_similarity(self, text1: str, text2: str) -> float:
        """Calculate Jaccard similarity using shingles"""
        shingles1 = self.create_shingles(text1)
        shingles2 = self.create_shingles(text2)

        if not shingles1 and not shingles2:
            return 1.0

        intersection = len(shingles1.intersection(shingles2))
        union = len(shingles1.union(shingles2))

        return intersection / union if union > 0 else 0.0

    def minhash_similarity(self, text1: str, text2: str) -> float:
        """Calculate MinHash similarity"""
        shingles1 = self.create_shingles(text1)
        shingles2 = self.create_shingles(text2)

        # Create MinHash signatures
        m1 = MinHash(num_perm=128)
        m2 = MinHash(num_perm=128)

        for shingle in shingles1:
            m1.update(shingle.encode('utf8'))

        for shingle in shingles2:
            m2.update(shingle.encode('utf8'))

        return m1.jaccard(m2)

    def cosine_similarity_score(self, text1: str, text2: str) -> float:
        """Calculate TF-IDF cosine similarity"""
        try:
            processed1 = self.preprocess_text(text1)
            processed2 = self.preprocess_text(text2)

            if not processed1 or not processed2:
                return 0.0

            tfidf_matrix = self.vectorizer.fit_transform([processed1, processed2])
            cosine_sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]

            return cosine_sim

        except:
            return 0.0

    def semantic_similarity(self, text1: str, text2: str) -> float:
        """Calculate semantic similarity using Sentence-BERT"""
        try:
            if not self.model:
                self.initialize()

            # Get embeddings
            embeddings = self.model.encode([text1, text2])

            # Calculate cosine similarity
            similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]

            return float(similarity)

        except:
            return 0.0

    def code_similarity(self, code1: str, code2: str) -> float:
        """Simple code similarity using sequence matching"""
        # Normalize code (remove comments and extra spaces)
        def normalize_code(code):
            # Remove comments
            code = re.sub(r'#.*?\n', '\n', code)  # Python comments
            code = re.sub(r'//.*?\n', '\n', code)  # C++ comments
            code = re.sub(r'/\*.*?\*/', '', code, flags=re.DOTALL)  # Multi-line comments

            # Remove extra whitespace
            code = re.sub(r'\s+', ' ', code).strip()

            return code

        normalized1 = normalize_code(code1)
        normalized2 = normalize_code(code2)

        # Calculate sequence similarity
        return SequenceMatcher(None, normalized1, normalized2).ratio()

    def detect_plagiarism(self, text1: str, text2: str, file_type: str = 'text') -> Dict[str, Any]:
        """Main function to detect plagiarism"""
        results = {
            'file_type': file_type,
            'jaccard_similarity': 0.0,
            'minhash_similarity': 0.0,
            'cosine_similarity': 0.0,
            'semantic_similarity': 0.0,
            'code_similarity': 0.0,
            'overall_similarity': 0.0,
            'is_plagiarized': False
        }

        try:
            if file_type == 'code':
                # Code similarity
                results['code_similarity'] = self.code_similarity(text1, text2)
                results['jaccard_similarity'] = self.jaccard_similarity(text1, text2)
                results['overall_similarity'] = (results['code_similarity'] + results['jaccard_similarity']) / 2
            else:
                # Text similarity
                results['jaccard_similarity'] = self.jaccard_similarity(text1, text2)
                results['minhash_similarity'] = self.minhash_similarity(text1, text2)
                results['cosine_similarity'] = self.cosine_similarity_score(text1, text2)
                results['semantic_similarity'] = self.semantic_similarity(text1, text2)

                # Overall similarity (weighted average)
                results['overall_similarity'] = (
                    results['jaccard_similarity'] * 0.25 +
                    results['minhash_similarity'] * 0.25 +
                    results['cosine_similarity'] * 0.25 +
                    results['semantic_similarity'] * 0.25
                )

            # Determine if plagiarized (threshold: 0.7)
            results['is_plagiarized'] = results['overall_similarity'] > 0.7

            # Round all similarity scores
            for key in results:
                if 'similarity' in key and isinstance(results[key], float):
                    results[key] = round(results[key], 4)

        except Exception as e:
            print(f"Error in plagiarism detection: {e}")

        return results

    def batch_compare(self, texts: List[str], labels: List[str] = None) -> pd.DataFrame:
        """Compare multiple texts and return results as DataFrame"""
        if labels is None:
            labels = [f"Document {i+1}" for i in range(len(texts))]

        results = []

        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                result = self.detect_plagiarism(texts[i], texts[j])
                result['document1'] = labels[i]
                result['document2'] = labels[j]
                results.append(result)

        return pd.DataFrame(results)

print("PlagiarismDetector class created!")
  

## 3. File Processing Utilities

 
def extract_text_from_file(file_path: str) -> str:
    """Extract text from various file formats"""
    file_path = Path(file_path)
    extension = file_path.suffix.lower()

    try:
        if extension == '.txt':
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()

        elif extension == '.pdf':
            text = ""
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
            return text

        elif extension == '.docx':
            doc = docx.Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text

        elif extension in ['.py', '.cpp', '.c', '.h', '.js', '.java']:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()

        else:
            return "Unsupported file format"

    except Exception as e:
        return f"Error reading file: {str(e)}"

def determine_file_type(filename: str) -> str:
    """Determine if file is text or code"""
    code_extensions = {'.py', '.cpp', '.c', '.h', '.js', '.java', '.cs', '.php'}
    extension = Path(filename).suffix.lower()

    return 'code' if extension in code_extensions else 'text'

print("File processing utilities created!")
  

## 4. Testing and Model Validation

 
# Initialize the detector
detector = PlagiarismDetector()
detector.initialize()

# Test with sample texts
sample_text1 = """
Machine learning is a subset of artificial intelligence that focuses on algorithms 
and statistical models. It enables computer systems to perform tasks without 
explicit instructions by learning from data patterns.
"""

sample_text2 = """
Artificial intelligence includes machine learning, which concentrates on algorithms 
and statistical models. It allows computer systems to execute tasks without 
explicit programming by learning from data patterns.
"""

sample_code1 = """
def bubble_sort(arr):
    n = len(arr)
    for i in range(n):
        for j in range(0, n - i - 1):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
    return arr
"""

sample_code2 = """
def sort_array(data):
    length = len(data)
    for i in range(length):
        for j in range(0, length - i - 1):
            if data[j] > data[j + 1]:
                data[j], data[j + 1] = data[j + 1], data[j]
    return data
"""

# Test text similarity
print("=== TEXT SIMILARITY TEST ===")
text_result = detector.detect_plagiarism(sample_text1, sample_text2, 'text')
for key, value in text_result.items():
    print(f"{key}: {value}")

print("\n=== CODE SIMILARITY TEST ===")
code_result = detector.detect_plagiarism(sample_code1, sample_code2, 'code')
for key, value in code_result.items():
    print(f"{key}: {value}")

## 5. Save the Model

# Save the trained detector
os.makedirs('models', exist_ok=True)

# Save the detector object
with open('models/plagiarism_detector.pkl', 'wb') as f:
    pickle.dump(detector, f)

# Also save individual components for flexibility
model_components = {
    'vectorizer': detector.vectorizer,
    'stop_words': detector.stop_words
}

with open('models/model_components.pkl', 'wb') as f:
    pickle.dump(model_components, f)

print("Model saved successfully!")
print("Files saved:")
print("- models/plagiarism_detector.pkl")
print("- models/model_components.pkl")
  

## 6. Model Performance Analysis

 
def analyze_performance():
    """Analyze model performance with various test cases"""

    # Test cases
    test_cases = [
        {
            'name': 'High Similarity Text',
            'text1': 'The quick brown fox jumps over the lazy dog.',
            'text2': 'A quick brown fox jumps over a lazy dog.',
            'expected': 'High'
        },
        {
            'name': 'Medium Similarity Text', 
            'text1': 'Machine learning is important for data science.',
            'text2': 'Data science relies heavily on machine learning techniques.',
            'expected': 'Medium'
        },
        {
            'name': 'Low Similarity Text',
            'text1': 'The weather is sunny today.',
            'text2': 'I enjoy reading books in my spare time.',
            'expected': 'Low'
        }
    ]

    results = []

    for test in test_cases:
        result = detector.detect_plagiarism(test['text1'], test['text2'])
        results.append({
            'Test Case': test['name'],
            'Expected': test['expected'],
            'Overall Similarity': result['overall_similarity'],
            'Jaccard': result['jaccard_similarity'],
            'Semantic': result['semantic_similarity'],
            'Is Plagiarized': result['is_plagiarized']
        })

    df = pd.DataFrame(results)
    print(df)

    # Visualize results
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    similarity_metrics = ['jaccard_similarity', 'minhash_similarity', 'cosine_similarity', 'semantic_similarity']

    for i, test in enumerate(test_cases):
        result = detector.detect_plagiarism(test['text1'], test['text2'])
        values = [result[metric] for metric in similarity_metrics]
        plt.plot(similarity_metrics, values, marker='o', label=test['name'])

    plt.title('Similarity Metrics Comparison')
    plt.ylabel('Similarity Score')
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    overall_scores = [detector.detect_plagiarism(test['text1'], test['text2'])['overall_similarity'] 
                     for test in test_cases]
    test_names = [test['name'] for test in test_cases]

    colors = ['red' if score > 0.7 else 'orange' if score > 0.4 else 'green' for score in overall_scores]
    plt.bar(test_names, overall_scores, color=colors, alpha=0.7)
    plt.title('Overall Similarity Scores')
    plt.ylabel('Similarity Score')
    plt.xticks(rotation=45)
    plt.axhline(y=0.7, color='r', linestyle='--', label='Plagiarism Threshold')
    plt.legend()

    plt.tight_layout()
    plt.show()

    return df

# Run performance analysis
performance_df = analyze_performance()
  

## 7. Export for Streamlit

 
# Create a simplified version for Streamlit
def create_streamlit_detector():
    """Create a lightweight detector for Streamlit"""

    # Save essential functions and data
    streamlit_utils = {
        'preprocess_text': detector.preprocess_text,
        'create_shingles': detector.create_shingles,
        'jaccard_similarity': detector.jaccard_similarity,
        'minhash_similarity': detector.minhash_similarity,
        'cosine_similarity_score': detector.cosine_similarity_score,
        'semantic_similarity': detector.semantic_similarity,
        'code_similarity': detector.code_similarity,
        'detect_plagiarism': detector.detect_plagiarism,
        'extract_text_from_file': extract_text_from_file,
        'determine_file_type': determine_file_type
    }

    with open('models/streamlit_utils.pkl', 'wb') as f:
        pickle.dump(streamlit_utils, f)

    print("Streamlit utilities saved to models/streamlit_utils.pkl")

create_streamlit_detector()

print("\n🎉 Plagiarism Detection Model is ready!")
print("\nNext steps:")
print("1. Run the Streamlit app: streamlit run app.py")
print("2. Upload files and test the model")
print("3. Deploy to Streamlit Cloud for public access")
  
