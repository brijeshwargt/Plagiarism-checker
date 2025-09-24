# 🔍 Simple Plagiarism Detector

A streamlined plagiarism detection system using machine learning algorithms, built with Python and deployed via Streamlit for easy use.

## 🎯 Features

### ✨ **What it does:**
- **Text Similarity**: Advanced analysis using Jaccard, MinHash, TF-IDF, and Sentence-BERT
- **Code Similarity**: Detects copied code with variable renaming using AST analysis  
- **Multi-format Support**: Text files (.txt), PDFs (.pdf), Word docs (.docx), and code files (.py, .cpp, .c, etc.)
- **Visual Results**: Color-coded similarity scores with detailed breakdowns
- **Real-time Analysis**: Instant results with progress indicators

### 🧠 **Algorithms Used:**
1. **Jaccard Similarity**: Measures overlap using k-shingles
2. **MinHash + LSH**: Efficient similarity estimation for large documents
3. **TF-IDF Cosine**: Traditional information retrieval similarity
4. **Sentence-BERT**: Deep learning semantic similarity using transformers
5. **AST Comparison**: Code structure analysis for programming files

## 🚀 Quick Start

### **Option 1: Simple Setup (Recommended)**

1. **Download the project files** and organize them like this:
   ```
   simple_plagiarism_checker/
   ├── app.py                          # Main Streamlit app
   ├── plagiarism_model_notebook.py    # Model development (optional)
   ├── requirements.txt                # Dependencies
   ├── README.md                       # This file
   ├── data/                          # Sample test files
   │   ├── sample_text1.txt
   │   ├── sample_text2.txt  
   │   ├── sample_code1.py
   │   └── sample_code2.py
   └── models/                        # Model storage (created automatically)
   ```

2. **Install Python 3.8+** (if not already installed)

3. **Set up the environment:**
   ```bash
   # Navigate to project directory
   cd simple_plagiarism_checker

   # Create virtual environment
   python -m venv venv

   # Activate virtual environment
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate

   # Install dependencies
   pip install -r requirements.txt
   ```

4. **Run the application:**
   ```bash
   streamlit run app.py
   ```

5. **Open your browser** and go to: `http://localhost:8501`

### **Option 2: One-Command Setup (Advanced)**

If you prefer automation, create this setup script:

**setup.py:**
```python
import subprocess
import sys
import os

def run_command(command):
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error: {result.stderr}")
        return False
    print(result.stdout)
    return True

def main():
    print("🚀 Setting up Simple Plagiarism Detector...")

    # Create virtual environment
    if not run_command("python -m venv venv"):
        return

    # Determine activation command based on OS
    if os.name == 'nt':  # Windows
        activate_cmd = "venv\\Scripts\\activate"
        pip_cmd = "venv\\Scripts\\pip"
    else:  # macOS/Linux
        activate_cmd = "source venv/bin/activate"
        pip_cmd = "venv/bin/pip"

    # Install requirements
    print("📦 Installing dependencies...")
    if not run_command(f"{pip_cmd} install -r requirements.txt"):
        return

    print("✅ Setup complete!")
    print("\n🎉 To run the application:")
    print(f"1. Activate environment: {activate_cmd}")
    print("2. Run app: streamlit run app.py")
    print("3. Open browser: http://localhost:8501")

if __name__ == "__main__":
    main()
```

Then run: `python setup.py`

## 📊 How to Use

### **1. Basic Usage**
1. **Start the app**: `streamlit run app.py`
2. **Upload 2 files** you want to compare using the file uploaders
3. **Click "Analyze for Plagiarism"** 
4. **View results** with color-coded similarity scores

### **2. Interpreting Results**

| Similarity Level | Score Range | Color | Meaning |
|------------------|------------|-------|---------|
| 🔴 **High** | 70-100% | Red | Likely plagiarism |
| 🟡 **Medium** | 40-69% | Yellow | Some similarity, investigate |
| 🟢 **Low** | 0-39% | Green | Minimal similarity |

### **3. Quick Testing**
Use the provided sample files in the `data/` folder:
- Upload `sample_text1.txt` and `sample_text2.txt` (expect ~85% similarity)
- Upload `sample_code1.py` and `sample_code2.py` (expect ~90% similarity)

## 🛠️ Technical Details

### **System Requirements**
- Python 3.8 or higher
- 4GB+ RAM (for Sentence-BERT model)
- Internet connection (first run only, to download AI models)

### **Dependencies**
- `streamlit` - Web interface
- `sentence-transformers` - Semantic similarity
- `scikit-learn` - TF-IDF and cosine similarity
- `datasketch` - MinHash and LSH
- `nltk` - Text preprocessing
- `PyPDF2`, `python-docx` - File processing

### **Performance**
- **Small files** (<1MB): ~2-5 seconds
- **Medium files** (1-10MB): ~10-30 seconds  
- **Large files** (>10MB): ~1-3 minutes

## 🌐 Deployment Options

### **Local Deployment** 
Already covered above - just run `streamlit run app.py`

### **Streamlit Community Cloud** (Free & Easy)
1. **Push code to GitHub** repository
2. **Visit** [share.streamlit.io](https://share.streamlit.io)
3. **Connect your GitHub** account
4. **Select your repository** and branch
5. **Set main file path**: `app.py`
6. **Click Deploy** - Your app will be live at `https://yourapp.streamlit.app`

### **Other Cloud Platforms**
- **Heroku**: Add `setup.sh` and `Procfile` for Heroku deployment
- **Railway**: Direct GitHub integration with automatic deployments  
- **DigitalOcean**: App Platform with container deployment

## 🧪 Testing the System

### **Test Cases Included:**
1. **High Similarity Text**: AI/ML articles with paraphrasing (~85% similarity)
2. **High Similarity Code**: Bubble sort with renamed variables (~90% similarity)
3. **Mixed Content**: Compare code vs text (should show low similarity)

### **Create Your Own Tests:**
```python
# Run this in the Streamlit app's "Quick Test" section
text1 = "Your first document text here..."
text2 = "Your second document text here..."
# Click "Test Similarity"
```

## 🔧 Customization

### **Adjust Similarity Thresholds:**
In the app sidebar, use the slider to change the plagiarism detection threshold (default: 70%).

### **Add New File Formats:**
Edit the `extract_text_from_file()` function in `app.py` to support additional file types.

### **Modify Algorithms:**
The `PlagiarismDetector` class in `app.py` contains all similarity algorithms. You can adjust weights in the `detect_plagiarism()` method:

```python
# Current weights (equal importance)
results['overall_similarity'] = (
    results['jaccard_similarity'] * 0.25 +
    results['minhash_similarity'] * 0.25 + 
    results['cosine_similarity'] * 0.25 +
    results['semantic_similarity'] * 0.25
)

# Example: Emphasize semantic similarity  
results['overall_similarity'] = (
    results['jaccard_similarity'] * 0.15 +
    results['minhash_similarity'] * 0.15 +
    results['cosine_similarity'] * 0.20 +
    results['semantic_similarity'] * 0.50  # Higher weight
)
```

## 📈 Model Development

The `plagiarism_model_notebook.py` file contains the full model development process including:
- Data preprocessing techniques
- Algorithm implementation details
- Performance analysis and visualization  
- Model validation with test cases

You can run this as a regular Python script or copy the content into a Jupyter notebook for interactive development.

## 🤝 Contributing

Feel free to enhance the system:
1. **Add more file formats** (PowerPoint, LaTeX, etc.)
2. **Implement language detection** for multi-lingual support
3. **Add batch processing** for multiple file comparisons
4. **Create API endpoints** for programmatic access
5. **Improve UI/UX** with additional visualizations

## 📝 Example Results

**Text Analysis Example:**
```
📄 Document1.txt vs Document2.txt
🔴 HIGH SIMILARITY: 87.5%

📊 Detailed Analysis:
- Jaccard Similarity: 78.2%
- MinHash Similarity: 85.1% 
- TF-IDF Cosine: 89.3%
- Semantic (BERT): 92.4%

⚠️ POTENTIAL PLAGIARISM DETECTED
```

**Code Analysis Example:**
```  
💻 script1.py vs script2.py
🔴 HIGH SIMILARITY: 91.2%

📊 Detailed Analysis:
- Code Structure: 94.7%
- Text Similarity: 87.6%

⚠️ POTENTIAL PLAGIARISM DETECTED
```

## 💡 Pro Tips

1. **For best accuracy**: Compare documents of similar type and length
2. **Large documents**: The system works better with substantial text (100+ words)
3. **Code detection**: Clean, well-formatted code produces more accurate results
4. **False positives**: Common phrases and templates may trigger similarity - use human judgment
5. **Threshold tuning**: Adjust based on your specific use case (academic vs. commercial)

## 🆘 Troubleshooting

### **Common Issues:**

**"Module not found" errors:**
```bash
pip install -r requirements.txt
```

**Streamlit won't start:**
```bash
# Check if streamlit is installed
streamlit --version

# If not installed
pip install streamlit
```

**Model loading errors:**
- Ensure internet connection for first run
- Check that you have sufficient RAM (4GB+)
- Try restarting the application

**File upload issues:**
- Check file size (keep under 200MB for best performance)
- Ensure file format is supported
- Try converting to .txt for testing

---

🎉 **That's it!** You now have a fully functional plagiarism detection system. Happy analyzing! 

For questions or issues, refer to the model development notebook or create an issue in the repository.
