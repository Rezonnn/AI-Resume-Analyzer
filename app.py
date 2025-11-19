
from __future__ import annotations

import streamlit as st
import textwrap

from analyzer import ResumeAnalyzer, AnalysisResult

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 AI Resume Analyzer & Job Match Scorer")
st.write(
    "Paste your resume and a job description, and this tool will compute a **Job Fit Score**, "
    "highlight overlapping and missing skills, and suggest improvements."
)

with st.expander("ℹ️ How to use this tool", expanded=True):
    st.markdown(
        textwrap.dedent(
            '''
            1. Paste your **resume text** on the left.  
            2. Paste the **job description** on the right.  
            3. Click **Analyze** to compute the Job Fit Score and get insights.  

            > Tip: Export your resume as text or copy from PDF, and ensure the job posting text is complete.
            '''
        )
    )

col_resume, col_job = st.columns(2)

with col_resume:
    resume_text = st.text_area(
        "📄 Resume Text",
        height=260,
        placeholder="Paste your resume here...",
    )

with col_job:
    job_text = st.text_area(
        "📝 Job Description",
        height=260,
        placeholder="Paste the job description here...",
    )

analyze_btn = st.button("🔍 Analyze Resume vs Job", type="primary")

if analyze_btn:
    if not resume_text.strip() or not job_text.strip():
        st.error("Please paste both your resume and the job description before analyzing.")
    else:
        with st.spinner("Analyzing with AI... this may take a few seconds the first time."):
            try:
                analyzer = ResumeAnalyzer()
                result: AnalysisResult = analyzer.analyze(resume_text, job_text)
            except ImportError:
                st.error(
                    "It looks like `sentence-transformers` is not installed.\n\n"
                    "Please run:\n\n"
                    "```bash\npip install -r requirements.txt\n```"
                )
                result = None
            except Exception as e:
                st.exception(e)
                result = None

        if result is not None:
            st.success("Analysis complete! Scroll down to view detailed insights.")

            score_col, skills_col = st.columns([1, 1.2])

            with score_col:
                st.subheader("🎯 Job Fit Score")
                st.metric(
                    label="Overall Fit",
                    value=f"{result.job_fit_score:.1f} / 100",
                    help="Scaled from semantic similarity between your resume and the job description.",
                )
                st.caption(f"Raw similarity: `{result.similarity_raw:.3f}`")

            with skills_col:
                st.subheader("🧩 Skill Coverage")

                left_sub, right_sub = st.columns(2)
                with left_sub:
                    st.markdown("**Skills in your resume**")
                    if result.top_resume_skills:
                        st.write(", ".join(result.top_resume_skills))
                    else:
                        st.caption("_No recognizable technical skills detected from the keyword list._")

                with right_sub:
                    st.markdown("**Skills in the job description**")
                    if result.top_job_skills:
                        st.write(", ".join(result.top_job_skills))
                    else:
                        st.caption("_No recognizable technical skills detected from the keyword list._")

            st.divider()

            match_col, gap_col = st.columns(2)

            with match_col:
                st.subheader("✅ Overlapping Skills")
                if result.overlapping_skills:
                    st.success(", ".join(result.overlapping_skills))
                else:
                    st.caption("No overlapping skills detected from the current keyword list.")

            with gap_col:
                st.subheader("⚠️ Missing Skills")
                if result.missing_skills:
                    st.warning(
                        "These appear in the job description but not clearly in your resume:\n\n"
                        + ", ".join(result.missing_skills)
                    )
                else:
                    st.caption("No obvious missing skills based on the current skill keyword list.")

            st.divider()

            st.subheader("💡 Suggestions to Improve Your Resume")
            for s in result.suggestions:
                st.markdown(f"- {s}")

            with st.expander("🔎 Debug / Raw Info (for developers)", expanded=False):
                st.json(
                    {
                        "similarity_raw": result.similarity_raw,
                        "resume_skills_raw": result.debug.get("resume_skills_raw", []),
                        "job_skills_raw": result.debug.get("job_skills_raw", []),
                    }
                )
else:
    st.info("Paste your resume and a job description above, then click **Analyze** to get started.")
