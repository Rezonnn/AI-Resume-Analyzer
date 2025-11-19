
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Dict, Tuple, Set

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None  # type: ignore

SKILL_KEYWORDS = [
    "python", "javascript", "java", "c++", "c#", "sql", "nosql",
    "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch",
    "machine learning", "deep learning", "data science",
    "data analysis", "data visualization",
    "statistics", "probability",
    "git", "github", "docker",
    "api", "rest", "graphql",
    "flask", "django", "fastapi", "react", "node", "express",
    "aws", "gcp", "azure",
    "spark", "hadoop",
    "nlp", "natural language processing",
    "time series", "computer vision",
    "excel", "tableau", "power bi"
]

@dataclass
class AnalysisResult:
    job_fit_score: float
    similarity_raw: float
    top_resume_skills: List[str]
    top_job_skills: List[str]
    overlapping_skills: List[str]
    missing_skills: List[str]
    suggestions: List[str]
    debug: Dict

def _clean_text(text: str) -> str:
    text = text.replace("\r", " ")
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def _normalize_skill(s: str) -> str:
    return re.sub(r"[^a-z0-9+#+]", " ", s.lower()).strip()

def extract_skills(text: str) -> List[str]:
    text_lower = text.lower()
    found: Set[str] = set()

    for kw in SKILL_KEYWORDS:
        if kw.lower() in text_lower:
            found.add(kw)

    return sorted(found)

def scale_score(sim: float) -> float:
    score = (sim + 1) / 2 * 100
    return float(max(0, min(100, score)))

class ResumeAnalyzer:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        if SentenceTransformer is None:
            raise ImportError(
                "sentence-transformers is not installed. Please install it with "
                "`pip install sentence-transformers`."
            )
        self.model = SentenceTransformer(model_name)

    def embed(self, text: str) -> np.ndarray:
        emb = self.model.encode([text], convert_to_numpy=True)
        return emb

    def compute_similarity(self, resume_text: str, job_text: str) -> Tuple[float, float]:
        resume_vec = self.embed(resume_text)
        job_vec = self.embed(job_text)
        sim = float(cosine_similarity(resume_vec, job_vec)[0, 0])
        return sim, scale_score(sim)

    def analyze(self, resume_text: str, job_text: str) -> AnalysisResult:
        resume_clean = _clean_text(resume_text)
        job_clean = _clean_text(job_text)

        sim_raw, job_fit_score = self.compute_similarity(resume_clean, job_clean)

        resume_skills = extract_skills(resume_clean)
        job_skills = extract_skills(job_clean)

        norm_resume_skills = {_normalize_skill(s): s for s in resume_skills}
        norm_job_skills = {_normalize_skill(s): s for s in job_skills}

        overlapping_norm = set(norm_resume_skills.keys()) & set(norm_job_skills.keys())
        missing_norm = set(norm_job_skills.keys()) - set(norm_resume_skills.keys())

        overlapping = sorted({norm_job_skills[n] for n in overlapping_norm})
        missing = sorted({norm_job_skills[n] for n in missing_norm})

        suggestions = self._build_suggestions(job_fit_score, overlapping, missing)

        debug = {
            "sim_raw": sim_raw,
            "resume_skills_raw": resume_skills,
            "job_skills_raw": job_skills,
        }

        return AnalysisResult(
            job_fit_score=job_fit_score,
            similarity_raw=sim_raw,
            top_resume_skills=resume_skills,
            top_job_skills=job_skills,
            overlapping_skills=overlapping,
            missing_skills=missing,
            suggestions=suggestions,
            debug=debug,
        )

    def _build_suggestions(
        self,
        job_fit_score: float,
        overlapping: List[str],
        missing: List[str],
    ) -> List[str]:
        suggestions: List[str] = []

        if job_fit_score < 60:
            suggestions.append(
                "Your overall job fit score is on the lower side. Consider tailoring your summary and experience bullets directly to the job description."
            )
        elif job_fit_score < 80:
            suggestions.append(
                "Your profile is fairly aligned. You can likely improve your chances by explicitly reflecting more of the job's required skills in your recent experience."
            )
        else:
            suggestions.append(
                "Your resume is strongly aligned with this job. You may still want to fine-tune key bullets and metrics for maximum impact."
            )

        if missing:
            suggestions.append(
                "These important skills appear in the job description but not clearly in your resume: "
                + ", ".join(missing)
                + ". If you have experience with them, consider adding them to your skills or experience sections."
            )

        if overlapping:
            suggestions.append(
                "You're already highlighting relevant skills the job is looking for: "
                + ", ".join(overlapping[:8])
                + ". Make sure these appear in your most recent and impactful experience bullets."
            )

        if not missing and job_fit_score > 70:
            suggestions.append(
                "You cover most of the skills in the job description. Focus on adding concrete impact metrics (e.g., % improvements, time saved, revenue impact)."
            )

        suggestions.append(
            "Make sure your resume is easy to skim: use clear section headers, consistent formatting, and strong action verbs at the start of each bullet."
        )

        return suggestions
