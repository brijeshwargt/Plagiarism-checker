import streamlit as st
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from io import StringIO
import tempfile
import os

# Import necessary libraries for the model
import re
from typing import List, Dict, Any
import nltk
from sentence_transformers import SentenceTransformer
from datasketch import MinHash
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from difflib import SequenceMatcher
import PyPDF2
import docx
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Configure the page
st.set_page_config(
    page_title="Plagiarism Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }

    .similarity-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #667eea;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }

    .high-similarity {
        border-left-color: #dc3545 !important;
        background: #fff5f5 !important;
    }

    .medium-similarity {
        border-left-color: #ffc107 !important;
        background: #fffbf0 !important;
    }

    .low-similarity {
        border-left-color: #28a745 !important;
        background: #f0fff4 !important;
    }

    .metric-box {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
        margin: 0.5rem 0;
    }

    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        margin: 0;
    }

    .metric-label {
        font-size: 0.9rem;
        color: #666;
        margin: 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'detector' not in st.session_state:
    st.session_state.detector = None

@st.cache_resource
def load_detector():
    """Load the plagiarism detector model"""
    try:
        # Download NLTK data if needed
        try:
            nltk.data.find('tokenizers/punkt')
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)

        # Initialize detector (since we can't pickle the full model easily, we'll recreate it)
        return PlagiarismDetector()
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

class PlagiarismDetector:
    """Simplified plagiarism detector for Streamlit"""

    def __init__(self):
        self.model = None
        self.stop_words = set(stopwords.words('english'))
        self.vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)

    @st.cache_resource
    def initialize(_self):
        """Initialize the Sentence-BERT model"""
        _self.model = SentenceTransformer('all-MiniLM-L6-v2')
        return _self.model

    def preprocess_text(self, text: str) -> str:
        """Clean and preprocess text"""
        text = text.lower()
        text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()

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
                self.model = self.initialize()

            embeddings = self.model.encode([text1, text2])
            similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]

            return float(similarity)
        except:
            return 0.0

    def code_similarity(self, code1: str, code2: str) -> float:
        """Simple code similarity using sequence matching"""
        def normalize_code(code):
            # Remove comments and extra whitespace
            code = re.sub(r'#.*?\n', '\n', code)
            code = re.sub(r'//.*?\n', '\n', code)
            code = re.sub(r'/\*.*?\*/', '', code, flags=re.DOTALL)
            code = re.sub(r'\s+', ' ', code).strip()
            return code

        normalized1 = normalize_code(code1)
        normalized2 = normalize_code(code2)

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
                results['code_similarity'] = self.code_similarity(text1, text2)
                results['jaccard_similarity'] = self.jaccard_similarity(text1, text2)
                results['overall_similarity'] = (results['code_similarity'] + results['jaccard_similarity']) / 2
            else:
                results['jaccard_similarity'] = self.jaccard_similarity(text1, text2)
                results['minhash_similarity'] = self.minhash_similarity(text1, text2)
                results['cosine_similarity'] = self.cosine_similarity_score(text1, text2)
                results['semantic_similarity'] = self.semantic_similarity(text1, text2)

                results['overall_similarity'] = (
                    results['jaccard_similarity'] * 0.25 +
                    results['minhash_similarity'] * 0.25 +
                    results['cosine_similarity'] * 0.25 +
                    results['semantic_similarity'] * 0.25
                )

            results['is_plagiarized'] = results['overall_similarity'] > 0.7

            # Round all similarity scores
            for key in results:
                if 'similarity' in key and isinstance(results[key], float):
                    results[key] = round(results[key], 4)

        except Exception as e:
            st.error(f"Error in plagiarism detection: {e}")

        return results

def extract_text_from_file(uploaded_file) -> str:
    """Extract text from uploaded files"""
    try:
        if uploaded_file.type == "text/plain":
            return str(uploaded_file.read(), "utf-8")

        elif uploaded_file.type == "application/pdf":
            pdf_reader = PyPDF2.PdfReader(uploaded_file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            return text

        elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp_file:
                tmp_file.write(uploaded_file.read())
                tmp_file_path = tmp_file.name

            # Read with python-docx
            doc = docx.Document(tmp_file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"

            # Clean up temp file
            os.unlink(tmp_file_path)
            return text

        else:
            # Try to read as text
            return str(uploaded_file.read(), "utf-8")

    except Exception as e:
        return f"Error reading file: {str(e)}"

def determine_file_type(filename: str) -> str:
    """Determine if file is text or code"""
    code_extensions = {'.py', '.cpp', '.c', '.h', '.js', '.java', '.cs', '.php'}
    extension = Path(filename).suffix.lower()

    return 'code' if extension in code_extensions else 'text'

def display_results(results: Dict[str, Any], file1_name: str, file2_name: str):
    """Display similarity results with nice formatting"""

    overall_sim = results['overall_similarity']

    # Determine similarity level and color
    if overall_sim > 0.7:
        sim_level = "HIGH SIMILARITY"
        sim_class = "high-similarity"
        color = "#dc3545"
    elif overall_sim > 0.4:
        sim_level = "MEDIUM SIMILARITY" 
        sim_class = "medium-similarity"
        color = "#ffc107"
    else:
        sim_level = "LOW SIMILARITY"
        sim_class = "low-similarity"
        color = "#28a745"

    # Main result card
    st.markdown(f"""
    <div class="similarity-card {sim_class}">
        <h3 style="margin:0; color: {color};">{sim_level}</h3>
        <p style="margin:0.5rem 0;"><strong>{file1_name}</strong> vs <strong>{file2_name}</strong></p>
        <div style="display: flex; align-items: center;">
            <div class="metric-value" style="color: {color}; font-size: 3rem; margin-right: 1rem;">
                {overall_sim:.1%}
            </div>
            <div>
                <p style="margin:0; color: {color}; font-weight: bold;">
                    {'⚠️ POTENTIAL PLAGIARISM DETECTED' if results['is_plagiarized'] else '✅ No plagiarism detected'}
                </p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Detailed metrics
    st.subheader("📊 Detailed Analysis")

    col1, col2, col3, col4 = st.columns(4)

    if results['file_type'] == 'code':
        with col1:
            st.markdown(f"""
            <div class="metric-box">
                <p class="metric-value" style="color: #667eea;">{results['code_similarity']:.1%}</p>
                <p class="metric-label">Code Structure</p>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div class="metric-box">
                <p class="metric-value" style="color: #764ba2;">{results['jaccard_similarity']:.1%}</p>
                <p class="metric-label">Text Similarity</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        with col1:
            st.markdown(f"""
            <div class="metric-box">
                <p class="metric-value" style="color: #667eea;">{results['jaccard_similarity']:.1%}</p>
                <p class="metric-label">Jaccard</p>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div class="metric-box">
                <p class="metric-value" style="color: #764ba2;">{results['minhash_similarity']:.1%}</p>
                <p class="metric-label">MinHash</p>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown(f"""
            <div class="metric-box">
                <p class="metric-value" style="color: #f093fb;">{results['cosine_similarity']:.1%}</p>
                <p class="metric-label">TF-IDF Cosine</p>
            </div>
            """, unsafe_allow_html=True)

        with col4:
            st.markdown(f"""
            <div class="metric-box">
                <p class="metric-value" style="color: #f5576c;">{results['semantic_similarity']:.1%}</p>
                <p class="metric-label">Semantic (BERT)</p>
            </div>
            """, unsafe_allow_html=True)

    # Visualization
    if results['file_type'] != 'code':
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))

        metrics = ['Jaccard', 'MinHash', 'TF-IDF Cosine', 'Semantic (BERT)']
        values = [
            results['jaccard_similarity'],
            results['minhash_similarity'],
            results['cosine_similarity'],
            results['semantic_similarity']
        ]

        colors = ['#667eea', '#764ba2', '#f093fb', '#f5576c']
        bars = ax.bar(metrics, values, color=colors, alpha=0.8)

        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{value:.2%}', ha='center', va='bottom', fontweight='bold')

        ax.set_ylabel('Similarity Score', fontweight='bold')
        ax.set_title('Similarity Metrics Breakdown', fontweight='bold', fontsize=14)
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3)

        # Add threshold line
        ax.axhline(y=0.7, color='red', linestyle='--', alpha=0.7, label='Plagiarism Threshold (70%)')
        ax.legend()

        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)

# Main App
def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🔍 Plagiarism & Similarity Detector</h1>
        <p>Advanced text and code similarity analysis powered by Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)

    # Load detector
    if st.session_state.detector is None:
        with st.spinner("🚀 Loading AI model... This may take a moment on first run."):
            st.session_state.detector = load_detector()

    if st.session_state.detector is None:
        st.error("❌ Failed to load the plagiarism detection model. Please check your internet connection.")
        return

    # Sidebar
    st.sidebar.header("📋 Instructions")
    st.sidebar.markdown("""
    **How to use:**
    1. Upload 2 files you want to compare
    2. The system will automatically detect if they're text or code files
    3. Get detailed similarity analysis with multiple metrics
    4. Results show overall similarity and breakdown by algorithm

    **Supported formats:**
    - Text: .txt, .pdf, .docx
    - Code: .py, .cpp, .c, .h, .js, .java
    """)

    st.sidebar.markdown("---")
    st.sidebar.header("🎛️ Settings")
    threshold = st.sidebar.slider("Plagiarism Threshold", 0.0, 1.0, 0.7, 0.05)

    # Main interface
    st.header("📁 Upload Files")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📄 File 1")
        file1 = st.file_uploader(
            "Choose first file",
            type=['txt', 'pdf', 'docx', 'py', 'cpp', 'c', 'h', 'js', 'java'],
            key="file1"
        )

        if file1:
            st.success(f"✅ {file1.name} uploaded ({file1.size} bytes)")

    with col2:
        st.subheader("📄 File 2")
        file2 = st.file_uploader(
            "Choose second file",
            type=['txt', 'pdf', 'docx', 'py', 'cpp', 'c', 'h', 'js', 'java'],
            key="file2"
        )

        if file2:
            st.success(f"✅ {file2.name} uploaded ({file2.size} bytes)")

    # Analysis section
    if file1 and file2:
        st.markdown("---")

        if st.button("🔍 **Analyze for Plagiarism**", type="primary"):
            with st.spinner("🧠 Analyzing documents... This may take a few moments."):

                # Extract text from files
                text1 = extract_text_from_file(file1)
                text2 = extract_text_from_file(file2)

                # Check for extraction errors
                if text1.startswith("Error") or text2.startswith("Error"):
                    st.error("❌ Error extracting text from one or both files. Please check file format and try again.")
                    return

                # Determine file types
                file_type1 = determine_file_type(file1.name)
                file_type2 = determine_file_type(file2.name)

                # Use code analysis if both are code files
                analysis_type = 'code' if file_type1 == 'code' and file_type2 == 'code' else 'text'

                # Perform analysis
                results = st.session_state.detector.detect_plagiarism(text1, text2, analysis_type)

                # Update threshold
                results['is_plagiarized'] = results['overall_similarity'] > threshold

                # Display results
                st.markdown("---")
                st.header("📊 Analysis Results")

                display_results(results, file1.name, file2.name)

                # Additional insights
                st.markdown("---")
                st.subheader("💡 Insights")

                if results['is_plagiarized']:
                    st.warning(f"""
                    ⚠️ **Potential plagiarism detected!**

                    The overall similarity score of {results['overall_similarity']:.1%} exceeds the threshold of {threshold:.1%}.
                    This suggests significant overlap between the documents that warrants further investigation.
                    """)
                else:
                    st.success(f"""
                    ✅ **No plagiarism detected**

                    The overall similarity score of {results['overall_similarity']:.1%} is below the threshold of {threshold:.1%}.
                    While there may be some common elements, this appears to be original work.
                    """)

                # Show text previews if not too long
                with st.expander("📖 Document Previews"):
                    col1, col2 = st.columns(2)

                    with col1:
                        st.subheader(f"📄 {file1.name}")
                        preview1 = text1[:500] + "..." if len(text1) > 500 else text1
                        st.text_area("Preview", preview1, height=200, key="preview1")

                    with col2:
                        st.subheader(f"📄 {file2.name}")
                        preview2 = text2[:500] + "..." if len(text2) > 500 else text2
                        st.text_area("Preview", preview2, height=200, key="preview2")

    # Quick test section
    st.markdown("---")
    st.header("🧪 Quick Test")
    st.markdown("Try the detector with sample text:")

    col1, col2 = st.columns(2)

    with col1:
        sample_text1 = st.text_area(
            "Sample Text 1",
            "Machine learning is a subset of artificial intelligence that enables computers to learn from data.",
            height=100
        )

    with col2:
        sample_text2 = st.text_area(
            "Sample Text 2", 
            "Artificial intelligence includes machine learning, which allows computers to learn from data patterns.",
            height=100
        )

    if st.button("🔍 Test Similarity"):
        if sample_text1 and sample_text2:
            with st.spinner("Analyzing..."):
                results = st.session_state.detector.detect_plagiarism(sample_text1, sample_text2, 'text')
                display_results(results, "Sample Text 1", "Sample Text 2")
        else:
            st.warning("Please enter text in both areas.")

if __name__ == "__main__":
    main()
