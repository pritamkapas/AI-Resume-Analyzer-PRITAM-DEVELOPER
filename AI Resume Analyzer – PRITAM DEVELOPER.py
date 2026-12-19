# ============================================================
# AI RESUME ANALYZER | PRITAM DEVELOPER
# Single-file Streamlit final-year portfolio project
# ============================================================

import streamlit as st
import sqlite3
import hashlib
import secrets
import re
import io
import html
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.units import mm


# --------------------------- CONFIG ---------------------------

APP_TITLE = "AI Resume Analyzer"
DB_PATH = Path(__file__).with_name("resume_analyzer.db")
MAX_FILE_SIZE = 10 * 1024 * 1024

SKILLS = [
    "python", "java", "c", "c++", "c#", "javascript", "typescript",
    "html", "css", "react", "angular", "node.js", "sql", "mysql",
    "postgresql", "mongodb", "sqlite", "django", "flask", "fastapi",
    "streamlit", "machine learning", "deep learning",
    "artificial intelligence", "natural language processing",
    "data science", "data analysis", "pandas", "numpy", "matplotlib",
    "seaborn", "scikit-learn", "tensorflow", "pytorch", "excel",
    "power bi", "tableau", "git", "github", "docker", "linux",
    "aws", "azure", "google cloud", "rest api", "api",
    "communication", "teamwork", "leadership", "problem solving",
    "project management", "agile", "software testing",
    "debugging", "cybersecurity", "networking", "data structures",
    "algorithms"
]

EDUCATION_TERMS = [
    "b.tech", "btech", "b.e", "bachelor", "b.sc", "bca", "mca",
    "m.tech", "mtech", "master", "mba", "diploma", "higher secondary",
    "secondary", "computer science", "university", "college"
]

SECTION_TERMS = [
    "summary", "objective", "education", "experience",
    "work experience", "projects", "skills", "certifications",
    "achievements"
]


# --------------------------- DATABASE ---------------------------

def db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    with db_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                score INTEGER NOT NULL,
                skills TEXT,
                email TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        """)


def hash_password(password, salt=None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), 200_000
    ).hex()
    return digest, salt


def register_user(username, password):
    username = username.strip().lower()
    if len(username) < 3:
        return False, "Username must contain at least 3 characters."
    if len(password) < 8:
        return False, "Password must contain at least 8 characters."
    password_hash, salt = hash_password(password)
    try:
        with db_connection() as conn:
            conn.execute(
                """INSERT INTO users(username,password_hash,salt,created_at)
                   VALUES(?,?,?,?)""",
                (username, password_hash, salt,
                 datetime.now().isoformat(timespec="seconds"))
            )
        return True, "Account created successfully. Please sign in."
    except sqlite3.IntegrityError:
        return False, "This username already exists. Try another username."


def authenticate(username, password):
    with db_connection() as conn:
        row = conn.execute(
            "SELECT id,password_hash,salt FROM users WHERE username=?",
            (username.strip().lower(),)
        ).fetchone()
    if not row:
        return None
    candidate, _ = hash_password(password, row[2])
    return row[0] if secrets.compare_digest(candidate, row[1]) else None


def save_analysis(user_id, filename, score, skills, email):
    with db_connection() as conn:
        conn.execute(
            """INSERT INTO analyses(user_id,filename,score,skills,email,created_at)
               VALUES(?,?,?,?,?,?)""",
            (user_id, filename, score, ", ".join(skills), email,
             datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        )


def get_history(user_id):
    with db_connection() as conn:
        return conn.execute(
            """SELECT filename,score,skills,email,created_at
               FROM analyses WHERE user_id=? ORDER BY id DESC""",
            (user_id,)
        ).fetchall()


# ------------------------ RESUME ANALYSIS -----------------------

def extract_pdf_text(pdf_bytes):
    reader = PdfReader(io.BytesIO(pdf_bytes))
    return "\n".join(page.extract_text() or "" for page in reader.pages).strip()


def find_email(text):
    match = re.search(
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text
    )
    return match.group(0) if match else "Not detected"


def find_phone(text):
    candidates = re.findall(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)", text)
    for item in candidates:
        digits = re.sub(r"\D", "", item)
        if 10 <= len(digits) <= 13:
            return item.strip()
    return "Not detected"


def extract_skills(text):
    lower = text.lower()
    found = []
    for skill in SKILLS:
        pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
        if re.search(pattern, lower):
            found.append(skill.title())
    return sorted(set(found))


def extract_education(text):
    lower = text.lower()
    found = [term for term in EDUCATION_TERMS if term in lower]
    return list(dict.fromkeys(term.title() for term in found))


def extract_experience_years(text):
    matches = re.findall(
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?experience",
        text.lower()
    )
    if not matches:
        matches = re.findall(
            r"experience\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*(?:years?|yrs?)",
            text.lower()
        )
    return max((float(value) for value in matches), default=0.0)


def detect_sections(text):
    lower = text.lower()
    return [term.title() for term in SECTION_TERMS if term in lower]


def analyze_resume(text):
    skills = extract_skills(text)
    education = extract_education(text)
    email = find_email(text)
    phone = find_phone(text)
    experience = extract_experience_years(text)
    sections = detect_sections(text)
    words = len(text.split())

    # Transparent educational indicator, not an ATS or hiring score.
    skill_points = min(len(skills) * 3, 30)
    education_points = 15 if education else 0
    contact_points = (5 if email != "Not detected" else 0) + (
        5 if phone != "Not detected" else 0
    )
    section_points = min(len(sections) * 3, 24)
    length_points = (
        15 if 250 <= words <= 900 else
        10 if 120 <= words < 250 or 900 < words <= 1300 else
        5 if words else 0
    )
    experience_points = 6 if experience > 0 else 0
    score = min(
        100, skill_points + education_points + contact_points +
        section_points + length_points + experience_points
    )

    suggestions = []
    if len(skills) < 5:
        suggestions.append(
            "Add relevant skills that you genuinely have, grouped by category."
        )
    if not education:
        suggestions.append(
            "Make your education section clear, including qualification, institution and year."
        )
    if email == "Not detected":
        suggestions.append("Add a professional email address.")
    if phone == "Not detected":
        suggestions.append("Add a contact number with country code if appropriate.")
    if "Projects" not in sections:
        suggestions.append(
            "Add 2–4 relevant projects and explain your contribution and results."
        )
    if "Experience" not in sections and "Work Experience" not in sections:
        suggestions.append(
            "If applicable, add internships, volunteering, freelance work or practical experience."
        )
    if words < 250:
        suggestions.append("Your resume looks brief; add relevant details without filler.")
    if words > 900:
        suggestions.append(
            "Consider shortening the resume and prioritizing the most relevant information."
        )
    if not suggestions:
        suggestions.append(
            "Good baseline structure detected. Tailor your resume to each role and proofread it."
        )

    return {
        "skills": skills, "education": education, "email": email,
        "phone": phone, "experience": experience, "sections": sections,
        "word_count": words, "score": score, "suggestions": suggestions,
        "score_parts": {
            "Skills": skill_points, "Education": education_points,
            "Contact": contact_points, "Sections": section_points,
            "Length": length_points, "Experience": experience_points
        }
    }


def job_match(resume_text, job_text):
    if not resume_text.strip() or not job_text.strip():
        return 0.0, []
    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform([resume_text, job_text])
        similarity = float(
            cosine_similarity(matrix[0:1], matrix[1:2])[0][0] * 100
        )
        resume_skills = set(extract_skills(resume_text))
        job_skills = set(extract_skills(job_text))
        return round(similarity, 1), sorted(job_skills - resume_skills)
    except ValueError:
        return 0.0, []


# -------------------------- PDF REPORT --------------------------

def create_pdf_report(result, filename):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
        topMargin=18*mm, bottomMargin=18*mm
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle", parent=styles["Title"],
        textColor=colors.HexColor("#2457D6"),
        alignment=TA_CENTER, spaceAfter=14
    ))
    story = [
        Paragraph("AI Resume Analyzer Report", styles["ReportTitle"]),
        Paragraph(f"<b>File:</b> {html.escape(filename)}", styles["Normal"]),
        Paragraph(
            f"<b>Generated:</b> {datetime.now().strftime('%d %b %Y, %I:%M %p')}",
            styles["Normal"]
        ),
        Spacer(1, 12),
        Paragraph(
            f"<b>Resume quality indicator: {result['score']}/100</b>",
            styles["Heading2"]
        ),
        Paragraph(
            "Educational heuristic indicator only. It is not an ATS result "
            "or a hiring prediction.", styles["Italic"]
        ),
        Spacer(1, 10),
        Paragraph("Contact information", styles["Heading2"]),
        Paragraph(
            f"Email: {html.escape(result['email'])}<br/>"
            f"Phone: {html.escape(result['phone'])}", styles["Normal"]
        ),
        Spacer(1, 8),
        Paragraph("Detected skills", styles["Heading2"]),
        Paragraph(
            html.escape(", ".join(result["skills"]) or "No skills detected."),
            styles["Normal"]
        ),
        Spacer(1, 8),
        Paragraph("Education keywords", styles["Heading2"]),
        Paragraph(
            html.escape(", ".join(result["education"]) or "None detected."),
            styles["Normal"]
        ),
        Spacer(1, 8),
        Paragraph("Improvement suggestions", styles["Heading2"])
    ]
    for item in result["suggestions"]:
        story.extend([
            Paragraph("• " + html.escape(item), styles["Normal"]),
            Spacer(1, 5)
        ])
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# --------------------------- DESIGN ----------------------------

def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;600;700;800&display=swap');

    :root {
      --bg: #080d18;
      --panel: #111b2d;
      --panel2: #14233a;
      --line: rgba(148,163,184,.16);
      --text: #edf4ff;
      --muted: #93a4bd;
      --cyan: #42e1d2;
      --blue: #6595ff;
      --purple: #a78bfa;
    }

    html, body, [class*="css"] {
      font-family: 'DM Sans', sans-serif;
    }
    .stApp {
      color: var(--text);
      background:
        radial-gradient(ellipse at 12% 0%, rgba(75,105,190,.20), transparent 34%),
        radial-gradient(ellipse at 92% 12%, rgba(36,205,190,.10), transparent 28%),
        var(--bg);
    }
    [data-testid="stHeader"] { background: rgba(8,13,24,.72); }
    [data-testid="stSidebar"] {
      background: linear-gradient(180deg,#111d31,#0b1423);
      border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] * { color: #dce8fa; }
    .block-container { max-width: 1420px; padding-top: 2rem; padding-bottom: 3rem; }
    h1,h2,h3 { font-family: 'Manrope',sans-serif !important; color: #f4f7ff !important; letter-spacing: -.035em; }
    p, label, .stMarkdown { color: #c2cee0; }

    div[data-testid="stMetric"] {
      background: linear-gradient(145deg,rgba(24,40,65,.98),rgba(15,25,43,.98));
      border: 1px solid var(--line);
      padding: 21px 22px;
      border-radius: 19px;
      box-shadow: 0 15px 35px rgba(0,0,0,.18);
      min-height: 118px;
    }
    [data-testid="stMetricLabel"] { color: #9fb2cd !important; font-weight: 600; }
    [data-testid="stMetricValue"] { color: #f5f8ff !important; font-weight: 800; }

    .stButton > button, .stDownloadButton > button,
    [data-testid="stFormSubmitButton"] button {
      border: 1px solid rgba(66,225,210,.40);
      border-radius: 12px;
      min-height: 2.85rem;
      font-weight: 800;
      color: #07131e;
      background: linear-gradient(105deg,#42e1d2,#78a5ff 58%,#b49aff);
      transition: all .2s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover,
    [data-testid="stFormSubmitButton"] button:hover {
      transform: translateY(-2px);
      box-shadow: 0 10px 28px rgba(66,225,210,.20);
      border-color: #42e1d2;
    }
    .stTextInput input, .stTextArea textarea, [data-baseweb="input"] input {
      background: #0b1526 !important;
      color: #f3f7ff !important;
      border: 1px solid #2b3d59 !important;
      border-radius: 11px !important;
    }
    .stTextInput input:focus, .stTextArea textarea:focus {
      border-color: #42e1d2 !important;
      box-shadow: 0 0 0 2px rgba(66,225,210,.12) !important;
    }
    [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid var(--line); }
    [data-baseweb="tab"] {
      background: #142139;
      border-radius: 10px 10px 0 0;
      padding: 10px 18px;
    }
    [data-baseweb="tab"][aria-selected="true"] { background: rgba(66,225,210,.14); }
    [data-testid="stFileUploader"] {
      background: rgba(18,31,51,.75);
      border: 1px dashed #4b6687;
      border-radius: 17px;
      padding: 15px;
    }
    [data-testid="stDataFrame"] {
      border: 1px solid var(--line);
      border-radius: 14px;
      overflow: hidden;
    }
    .login-brand {
      display:flex; align-items:center; justify-content:center; gap:12px;
      margin: 2px 0 12px;
    }
    .brand-mark {
      width:48px; height:48px; display:grid; place-items:center;
      border-radius:15px; color:#07131e; font-size:25px; font-weight:900;
      background:linear-gradient(135deg,#42e1d2,#8b9cff,#b49aff);
      box-shadow:0 8px 28px rgba(66,225,210,.18);
    }
    .brand-name { font:800 21px Manrope,sans-serif; letter-spacing:2px; color:#f5f8ff; }
    .brand-name span { color:#42e1d2; }
    .brand-sub { color:#8fa3bf; font-size:9px; letter-spacing:2.5px; font-weight:800; }
    .login-tag {
      text-align:center; color:#42e1d2; font-size:10px; letter-spacing:2.8px;
      font-weight:800; margin: 12px 0 8px;
    }
    .login-heading {
      text-align:center; font:800 clamp(29px,4vw,42px) Manrope,sans-serif;
      color:#f5f8ff; letter-spacing:-1.8px; line-height:1.12; margin:8px 0;
    }
    .login-heading span {
      background:linear-gradient(90deg,#42e1d2,#83a4ff,#b49aff);
      -webkit-background-clip:text; background-clip:text; color:transparent;
    }
    .login-copy { text-align:center; color:#9aabc3; font-size:13px; line-height:1.7; }
    .login-feature {
      display:flex; justify-content:center; flex-wrap:wrap; gap:8px; margin:18px 0 8px;
    }
    .login-feature span {
      color:#cbd8ea; background:#17263d; border:1px solid var(--line);
      border-radius:30px; padding:7px 11px; font-size:10px; font-weight:700;
    }
    .section-eyebrow {
      color:#42e1d2; text-transform:uppercase; letter-spacing:2px;
      font-size:10px; font-weight:800;
    }
    .hero-panel {
      padding:25px 28px; border-radius:22px; border:1px solid var(--line);
      background:linear-gradient(115deg,rgba(23,39,64,.96),rgba(15,32,48,.88));
      box-shadow:0 18px 45px rgba(0,0,0,.16); margin-bottom:20px;
    }
    .hero-panel h1 { margin:8px 0 5px; font-size:clamp(28px,4vw,39px); }
    .hero-panel p { margin:0; color:#9fb1ca; }
    .mini-card {
      padding:18px; min-height:132px; border-radius:17px;
      border:1px solid var(--line);
      background:linear-gradient(145deg,#172943,#101b2e);
    }
    .mini-icon { font-size:22px; margin-bottom:12px; }
    .mini-title { color:#f0f5ff; font-weight:800; font-size:14px; }
    .mini-desc { color:#91a5c1; font-size:11px; line-height:1.6; margin-top:5px; }
    .skill-chip {
      display:inline-block; margin:4px 5px 4px 0; padding:7px 11px;
      border-radius:20px; background:rgba(66,225,210,.10);
      border:1px solid rgba(66,225,210,.22); color:#a9f3eb; font-size:11px;
      font-weight:700;
    }
    .footer-credit {
      text-align:center; color:#71839d; font-size:10px; letter-spacing:2px;
      border-top:1px solid var(--line); padding:24px 0 5px; margin-top:38px;
    }
    .footer-credit b { color:#42e1d2; }
    hr { border-color:var(--line); }
    @media(max-width:700px) {
      .block-container { padding-left:1rem; padding-right:1rem; }
      .hero-panel { padding:20px; }
    }
    </style>
    """, unsafe_allow_html=True)


def render_footer():
    st.markdown(
        '<div class="footer-credit">BUILT WITH PYTHON · '
        '<b>PRITAM DEVELOPER</b> · AI RESUME ANALYZER</div>',
        unsafe_allow_html=True
    )


# --------------------------- LOGIN UI --------------------------

def show_login():
    left, center, right = st.columns([1, 1.12, 1])
    with center:
        with st.container(border=True):
            st.markdown("""
            <div class="login-brand">
              <div class="brand-mark">✦</div>
              <div>
                <div class="brand-name">RESUME<span>IQ</span></div>
                <div class="brand-sub">AI CAREER INTELLIGENCE</div>
              </div>
            </div>
            <div class="login-tag">✦ YOUR CAREER, UPGRADED ✦</div>
            <div class="login-heading">Welcome to your<br><span>career workspace.</span></div>
            <div class="login-copy">
              Analyze your resume, uncover your strengths and prepare<br>
              for your next opportunity with confidence.
            </div>
            <div class="login-feature">
              <span>✧ Resume insights</span><span>⌁ Skill matching</span><span>↗ PDF reports</span>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("---")
            login_tab, register_tab = st.tabs(["SIGN IN", "CREATE ACCOUNT"])

            with login_tab:
                with st.form("login_form", clear_on_submit=False):
                    username = st.text_input(
                        "Username", placeholder="Enter your username"
                    )
                    password = st.text_input(
                        "Password", type="password",
                        placeholder="Enter your password"
                    )
                    submitted = st.form_submit_button(
                        "Sign in to workspace  →", use_container_width=True
                    )
                if submitted:
                    user_id = authenticate(username, password)
                    if user_id:
                        st.session_state.user_id = user_id
                        st.session_state.username = username.strip().lower()
                        st.rerun()
                    else:
                        st.error("Incorrect username or password.")

            with register_tab:
                with st.form("register_form", clear_on_submit=True):
                    new_username = st.text_input(
                        "Choose username", placeholder="At least 3 characters"
                    )
                    new_password = st.text_input(
                        "Create password", type="password",
                        placeholder="Minimum 8 characters"
                    )
                    confirm = st.text_input(
                        "Confirm password", type="password",
                        placeholder="Enter password again"
                    )
                    submitted = st.form_submit_button(
                        "Create my account  →", use_container_width=True
                    )
                if submitted:
                    if new_password != confirm:
                        st.error("Passwords do not match.")
                    else:
                        ok, message = register_user(new_username, new_password)
                        (st.success if ok else st.error)(message)

            st.markdown(
                '<div class="login-copy">SECURE SIGN-IN · PRIVATE ACCOUNT HISTORY</div>',
                unsafe_allow_html=True
            )

    st.markdown(
        '<div class="footer-credit">DESIGNED & DEVELOPED BY '
        '<b>PRITAM DEVELOPER</b></div>',
        unsafe_allow_html=True
    )


# -------------------------- DASHBOARD --------------------------

def show_dashboard(history, username):
    total = len(history)
    average = sum(row[1] for row in history) / total if total else 0
    best = max((row[1] for row in history), default=0)

    st.markdown(f"""
    <div class="hero-panel">
      <div class="section-eyebrow">YOUR PERSONAL CAREER WORKSPACE</div>
      <h1>Welcome back, {html.escape(username.title())} 👋</h1>
      <p>Your next opportunity starts with understanding your strengths.
      Review your activity and continue improving your resume.</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("TOTAL ANALYSES", total, help="Number of resumes analyzed in this account")
    c2.metric("AVERAGE INDICATOR", f"{average:.1f}/100")
    c3.metric("BEST INDICATOR", f"{best}/100")

    st.markdown("### Explore your workspace")
    cards = st.columns(3)
    card_data = [
        ("📄", "Resume Analyzer", "Upload a PDF and discover skills, sections and improvement ideas."),
        ("🎯", "Job Matching", "Compare your resume text with a target job description."),
        ("📈", "Progress History", "Review previous analysis results and export your history.")
    ]
    for col, item in zip(cards, card_data):
        with col:
            st.markdown(
                f'<div class="mini-card"><div class="mini-icon">{item[0]}</div>'
                f'<div class="mini-title">{item[1]}</div>'
                f'<div class="mini-desc">{item[2]}</div></div>',
                unsafe_allow_html=True
            )

    st.markdown("### Recent activity")
    if history:
        recent = pd.DataFrame(
            history[:5],
            columns=["Resume file", "Indicator", "Detected skills", "Email", "Date"]
        )
        st.dataframe(recent[["Resume file", "Indicator", "Date"]],
                     use_container_width=True, hide_index=True)
    else:
        st.info("No analysis yet. Open **Analyze Resume** from the sidebar to begin.")

    st.caption(
        "Note: The resume indicator is a transparent educational heuristic. "
        "It is not an ATS score or a prediction of hiring success."
    )


# ------------------------ ANALYZE PAGE --------------------------

def show_analyze_page(user_id):
    st.markdown('<div class="section-eyebrow">RESUME INTELLIGENCE</div>',
                unsafe_allow_html=True)
    st.title("Analyze your resume")
    st.write("Upload a text-based PDF resume to extract useful career information.")

    uploaded = st.file_uploader(
        "Choose your resume (PDF only)",
        type=["pdf"],
        help="Maximum file size: 10 MB. Scanned image PDFs need OCR, which is not included."
    )

    if uploaded and st.button("✦ Analyze my resume", type="primary",
                              use_container_width=True):
        try:
            pdf_bytes = uploaded.getvalue()
            if len(pdf_bytes) > MAX_FILE_SIZE:
                st.error("Please upload a PDF smaller than 10 MB.")
            else:
                with st.spinner("Reading your resume and preparing insights..."):
                    text = extract_pdf_text(pdf_bytes)
                    if len(text.strip()) < 30:
                        st.error(
                            "Could not extract readable text. Export your resume "
                            "as a text-based PDF and try again."
                        )
                    else:
                        result = analyze_resume(text)
                        st.session_state.resume_text = text
                        st.session_state.resume_result = result
                        st.session_state.resume_filename = uploaded.name
                        save_analysis(
                            user_id, uploaded.name, result["score"],
                            result["skills"], result["email"]
                        )
                        st.success("Resume analysis completed successfully.")
        except Exception as exc:
            st.error(f"Could not analyze this PDF: {exc}")

    result = st.session_state.get("resume_result")
    if not result:
        st.markdown("### What you will get")
        a, b, c = st.columns(3)
        with a:
            st.markdown('<div class="mini-card"><div class="mini-icon">🧠</div><div class="mini-title">Skill detection</div><div class="mini-desc">Find technical and soft skills listed in your resume.</div></div>', unsafe_allow_html=True)
        with b:
            st.markdown('<div class="mini-card"><div class="mini-icon">📊</div><div class="mini-title">Resume insights</div><div class="mini-desc">See a transparent quality indicator and section breakdown.</div></div>', unsafe_allow_html=True)
        with c:
            st.markdown('<div class="mini-card"><div class="mini-icon">✨</div><div class="mini-title">Actionable tips</div><div class="mini-desc">Get practical suggestions to improve resume structure.</div></div>', unsafe_allow_html=True)
        return

    st.markdown("---")
    st.markdown("### Analysis overview")
    a, b, c, d = st.columns(4)
    a.metric("Resume indicator", f"{result['score']}/100")
    b.metric("Skills detected", len(result["skills"]))
    c.metric("Word count", result["word_count"])
    d.metric("Experience mentioned", f"{result['experience']:g} yrs")

    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("#### Score breakdown")
        score_df = pd.DataFrame({
            "Category": list(result["score_parts"].keys()),
            "Points": list(result["score_parts"].values())
        })
        fig = px.bar(
            score_df, x="Category", y="Points", color="Category",
            template="plotly_dark"
        )
        fig.update_layout(
            showlegend=False, paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10,r=10,t=25,b=10),
            font_color="#dce8fa"
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("#### Overall indicator")
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=result["score"],
            number={"suffix": "/100", "font": {"color": "#f3f7ff"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#9fb2cd"},
                "bar": {"color": "#42e1d2"},
                "bgcolor": "#15243a",
                "steps": [
                    {"range": [0, 50], "color": "#26364d"},
                    {"range": [50, 75], "color": "#344b68"},
                    {"range": [75, 100], "color": "#315d69"}
                ]
            }
        ))
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
            height=280, margin=dict(l=20,r=20,t=20,b=10)
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Resume details")
    x, y = st.columns(2)
    with x:
        with st.container(border=True):
            st.markdown("**Contact details detected**")
            st.write("Email:", result["email"])
            st.write("Phone:", result["phone"])
            st.markdown("**Education keywords**")
            st.write(", ".join(result["education"]) or "None detected")
    with y:
        with st.container(border=True):
            st.markdown("**Resume sections detected**")
            st.write(", ".join(result["sections"]) or "None detected")
            st.markdown("**Experience mentioned**")
            st.write(f"{result['experience']:g} years")

    st.markdown("### Skills detected")
    if result["skills"]:
        chips = "".join(
            f'<span class="skill-chip">{html.escape(skill)}</span>'
            for skill in result["skills"]
        )
        st.markdown(chips, unsafe_allow_html=True)
    else:
        st.warning("No matching skills were detected from the built-in skills list.")

    st.markdown("### Improvement recommendations")
    for index, suggestion in enumerate(result["suggestions"], start=1):
        st.write(f"**{index}.** {suggestion}")

    report_bytes = create_pdf_report(
        result, st.session_state.get("resume_filename", "resume.pdf")
    )
    st.download_button(
        "⬇ Download complete PDF analysis report",
        data=report_bytes,
        file_name="AI_Resume_Analysis_Report.pdf",
        mime="application/pdf",
        use_container_width=True
    )


# ------------------------- JOB MATCHING -------------------------

def show_job_matching():
    st.markdown('<div class="section-eyebrow">CAREER COMPATIBILITY</div>',
                unsafe_allow_html=True)
    st.title("Job description matching")
    result = st.session_state.get("resume_result")
    resume_text = st.session_state.get("resume_text", "")

    if not result or not resume_text:
        st.info("Analyze a resume first. Then return here to compare it with a job.")
        return

    job_text = st.text_area(
        "Paste the target job description",
        height=230,
        placeholder="Paste responsibilities, required skills and qualifications here..."
    )
    if st.button("✦ Compare resume with job", type="primary",
                 use_container_width=True):
        if not job_text.strip():
            st.error("Please paste a job description.")
        else:
            similarity, missing = job_match(resume_text, job_text)
            resume_skills = set(result["skills"])
            required_skills = set(extract_skills(job_text))
            matched = sorted(resume_skills & required_skills)

            st.session_state.job_match_result = {
                "similarity": similarity,
                "missing": missing,
                "matched": matched
            }

    match_result = st.session_state.get("job_match_result")
    if match_result:
        st.markdown("---")
        st.markdown("### Matching insights")
        c1, c2, c3 = st.columns(3)
        c1.metric("Text similarity", f"{match_result['similarity']}%")
        c2.metric("Shared skills", len(match_result["matched"]))
        c3.metric("Skills not detected", len(match_result["missing"]))
        st.progress(int(match_result["similarity"]))
        left, right = st.columns(2)
        with left:
            st.markdown("#### Skills found in both")
            if match_result["matched"]:
                st.write(", ".join(match_result["matched"]))
            else:
                st.info("No shared skills detected from the built-in list.")
        with right:
            st.markdown("#### Job skills not detected in resume")
            if match_result["missing"]:
                st.write(", ".join(match_result["missing"]))
            else:
                st.success("No missing skills detected from the built-in list.")
        st.caption(
            "Similarity uses TF-IDF text overlap. It is not a hiring probability "
            "or a guarantee of ATS performance. Only list skills you genuinely have."
        )


# ------------------------- HISTORY PAGE -------------------------

def show_history_page(history):
    st.markdown('<div class="section-eyebrow">YOUR PROGRESS</div>',
                unsafe_allow_html=True)
    st.title("Analysis history")
    if not history:
        st.info("Your history is empty. Analyze a resume to see your progress here.")
        return

    df = pd.DataFrame(
        history,
        columns=["Filename", "Indicator", "Detected skills", "Email", "Date"]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)

    chart_df = df.iloc[::-1].copy()
    chart = px.line(
        chart_df, x="Date", y="Indicator", markers=True,
        title="Resume indicator over time", template="plotly_dark"
    )
    chart.update_traces(line=dict(color="#42e1d2", width=3),
                        marker=dict(size=8, color="#a78bfa"))
    chart.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#dce8fa"
    )
    st.plotly_chart(chart, use_container_width=True)

    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇ Download history as CSV", csv_data,
        "AI_Resume_Analysis_History.csv", "text/csv"
    )


# ---------------------------- ABOUT ----------------------------

def show_about():
    st.markdown('<div class="section-eyebrow">PROJECT INFORMATION</div>',
                unsafe_allow_html=True)
    st.title("About this project")
    st.markdown("""
    <div class="hero-panel">
      <h1>AI Resume Analyzer</h1>
      <p>A Python portfolio project that extracts resume information,
      identifies listed skills, gives transparent resume-structure feedback
      and compares resume text with a target job description.</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("### Technology stack")
            st.write("🐍 Python")
            st.write("⚡ Streamlit")
            st.write("🗄️ SQLite")
            st.write("📄 PyPDF")
            st.write("📊 Pandas & Plotly")
            st.write("🧠 Scikit-learn (TF-IDF)")
            st.write("🧾 ReportLab")
    with c2:
        with st.container(border=True):
            st.markdown("### Main features")
            st.write("✓ Account registration and secure password hashing")
            st.write("✓ PDF resume text extraction")
            st.write("✓ Skills, education and section detection")
            st.write("✓ Transparent resume quality indicator")
            st.write("✓ Job-description text similarity")
            st.write("✓ PDF report and CSV history export")

    st.warning(
        "Limitations: this is an educational project, not a real hiring system, "
        "ATS certification or employment prediction. Keyword matching can miss "
        "synonyms and context. Scanned PDFs need OCR, which is not included. "
        "Use appropriate privacy and deletion controls before any public deployment."
    )


# ----------------------------- MAIN ----------------------------

def main():
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    init_db()
    inject_css()

    if "user_id" not in st.session_state:
        show_login()
        return

    user_id = st.session_state.user_id
    username = st.session_state.get("username", "User")
    history = get_history(user_id)

    with st.sidebar:
        st.markdown("""
        <div class="login-brand" style="justify-content:flex-start">
          <div class="brand-mark" style="width:40px;height:40px">✦</div>
          <div>
            <div class="brand-name" style="font-size:17px">RESUME<span>IQ</span></div>
            <div class="brand-sub">CAREER WORKSPACE</div>
          </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("---")
        st.caption(f"SIGNED IN AS  {username.upper()}")
        page = st.radio(
            "WORKSPACE MENU",
            ["Dashboard", "Analyze Resume", "Job Matching",
             "Analysis History", "About"],
            label_visibility="visible"
        )
        st.markdown("---")
        st.caption("PROJECT DEVELOPER")
        st.markdown("**PRITAM DEVELOPER**")
        if st.button("↪ Sign out", use_container_width=True):
            for key in [
                "user_id", "username", "resume_text", "resume_result",
                "resume_filename", "job_match_result"
            ]:
                st.session_state.pop(key, None)
            st.rerun()

    if page == "Dashboard":
        show_dashboard(history, username)
    elif page == "Analyze Resume":
        show_analyze_page(user_id)
    elif page == "Job Matching":
        show_job_matching()
    elif page == "Analysis History":
        show_history_page(history)
    elif page == "About":
        show_about()

    render_footer()


if __name__ == "__main__":
    main()
