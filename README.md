# 🧠 AI Resume Analyzer & Job Match Scorer

An AI-powered tool that analyzes a resume against a job description, computes a **Job Fit Score**, highlights **matching skills**, and suggests **improvements**. Built with Python, Streamlit, and sentence-transformers — perfect for showcasing NLP + ML skills in your portfolio.

## ✨ Features

- 🔍 **Job Fit Score (0–100)** using semantic similarity between resume and job description  
- 🧠 **NLP-powered analysis** with transformer embeddings (`all-MiniLM-L6-v2`)  
- 🎯 **Skill extraction** and overlap highlighting (what you match & what you're missing)  
- 📊 **Section-wise insights** (summary, experience, skills)  
- 💡 **Improvement suggestions** based on missing or weakly represented skills  
- 🌐 Clean, interactive **Streamlit UI** (runs in the browser locally)

## 🗂 Project Structure

```text
ai-resume-analyzer/
├─ app.py                # Streamlit UI
├─ analyzer.py           # Core NLP + scoring logic
├─ requirements.txt      # Python dependencies
└─ README.md             # Project documentation
```

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/ai-resume-analyzer.git
cd ai-resume-analyzer
```

### 2. Create a virtual environment (optional but recommended)

```bash
python -m venv .venv
source .venv/bin/activate  # macOS / Linux
# .venv\Scripts\activate  # Windows (PowerShell)
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints out (usually `http://localhost:8501`).

## 🧠 How It Works

1. Cleans and normalizes the resume and job text.  
2. Extracts key technical skills from both using a curated keyword list.  
3. Uses **sentence-transformers** to embed each text and compute cosine similarity.  
4. Scales the similarity to a 0–100 **Job Fit Score**.  
5. Highlights overlapping and missing skills.  
6. Generates suggestions to better align your resume with the job description.

## 🧪 Tech Stack

- Python 3  
- Streamlit  
- sentence-transformers  
- scikit-learn  
- numpy  

## 👤 Author

Built by **Rezon Hansel Gautama**  
- GitHub: https://github.com/Rezonnn  
- Portfolio: https://rezonnn.github.io/portfolio/  
- LinkedIn: https://linkedin.com/in/rezonhg  
