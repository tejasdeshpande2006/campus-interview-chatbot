"""Interview practice for IT engineering students."""

import json
import os
import re
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from urllib.parse import quote_plus
from xml.sax.saxutils import escape

import pandas as pd
import streamlit as st
from dotenv import dotenv_values, load_dotenv
from groq import Groq
from PyPDF2 import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import Preformatted, SimpleDocTemplate, Paragraph, Spacer


load_dotenv(Path(__file__).with_name(".env"))

MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
ROLES = [
    "Data Analyst",
    "Data Engineer",
    "ML Engineer",
    "Software Developer",
    "Database Administrator",
]
TOPICS = [
    "SQL & DBMS",
    "Python & Data Pipelines",
    "Machine Learning",
    "CS Fundamentals: OS/CN/DSA",
    "HR / Behavioral",
]
PRACTICE_TYPES = ["Interview questions", "Coding practice"]
DIFFICULTIES = ["Beginner / Fresher", "Intermediate", "Challenging"]
DIFFICULTY_GUIDANCE = {
    "Beginner / Fresher": (
        "Begin at entry level. Ask about one basic concept at a time, use familiar wording, "
        "and give enough context to understand the question. Prefer definitions, simple "
        "examples, and straightforward applications. Do not require advanced algorithms, "
        "multiple-step derivations, obscure terminology, or unstated assumptions. A beginner "
        "answer should be judged on the core idea, not advanced detail."
    ),
    "Intermediate": (
        "Assume core fundamentals are known. Ask practical application questions that combine "
        "a small number of concepts, and expect the candidate to explain trade-offs or edge cases."
    ),
    "Challenging": (
        "Ask rigorous, multi-step questions suitable for a strong placement candidate. Probe "
        "edge cases, complexity, design trade-offs, and deeper reasoning while staying within "
        "the selected topic and role."
    ),
}
TOPIC_SUBTOPICS = {
    "SQL & DBMS": [
        "Any SQL/DBMS topic",
        "Joins/CTEs/Window Functions",
        "Normalization & Indexing",
        "Transactions & Query Optimization",
    ],
    "Python & Data Pipelines": [
        "Any Python/pipeline topic",
        "ETL & Data Cleaning",
        "Python APIs & Data Structures",
        "Pandas & Data Transformation",
    ],
    "Machine Learning": [
        "Any machine learning topic",
        "Model Evaluation & Overfitting",
        "Feature Engineering",
        "Bias, Variance & Regularization",
    ],
}

HISTORY_PATH = Path(__file__).with_name("history.json")


def load_history():
    if not HISTORY_PATH.exists():
        return []
    data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{HISTORY_PATH.name} must contain a JSON list.")
    return data


def save_history_entry(entry):
    history = load_history()
    session_id = entry.get("session_id")
    for index, saved_entry in enumerate(history):
        if isinstance(saved_entry, dict) and saved_entry.get("session_id") == session_id:
            history[index] = entry
            break
    else:
        history.append(entry)
    temporary_path = HISTORY_PATH.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    temporary_path.replace(HISTORY_PATH)


def get_subtopic_options(practice_type, topic, coding_domain):
    if practice_type == "Coding practice":
        matching_topics = {
            "SQL & Databases": "SQL & DBMS",
            "Data Engineering & Pipelines": "Python & Data Pipelines",
            "Machine Learning": "Machine Learning",
        }
        topic = matching_topics.get(coding_domain, "")
    return TOPIC_SUBTOPICS.get(topic, [])


def difficulty_guidance(level):
    return DIFFICULTY_GUIDANCE.get(level, DIFFICULTY_GUIDANCE["Beginner / Fresher"])


def coding_difficulty_guidance(level, domain):
    if level == "Beginner / Fresher":
        domain_examples = {
            "DSA & Algorithms": "simple loops, strings, arrays, and basic counting; avoid recursion, graphs, dynamic programming, and tricky complexity proofs",
            "Data Analytics": "a small table/list task using filtering, counting, sums, or averages; avoid statistics jargon and multi-step transformations",
            "Machine Learning": "a basic data-preparation or single-metric task with all required formulas explained; avoid model-training pipelines and advanced math",
            "Deep Learning": "a beginner tensor/shape or activation-function concept with a tiny supplied example; avoid building or training a neural network from scratch",
            "Data Engineering & Pipelines": "a tiny parsing, validation, or transformation function; avoid distributed systems and orchestration concepts",
            "SQL & Databases": "one simple SELECT with a basic WHERE, ORDER BY, or one-table aggregate; avoid nested queries and window functions",
        }
        return (
            "Beginner constraint: make this a gentle 5-minute exercise that tests one clearly "
            "explained idea. State inputs and expected output explicitly, include a small "
            "starter scaffold, and avoid hidden tricks or advanced data structures. For this "
            f"domain, keep the task to {domain_examples.get(domain, 'one basic concept and a small example')}."
        )
    if level == "Intermediate":
        return (
            "Intermediate constraint: make this a practical 10-minute problem that combines "
            "a few familiar concepts, with at least one meaningful edge case. State assumptions."
        )
    return (
        "Challenging constraint: create a rigorous placement-level exercise that tests "
        "trade-offs, edge cases, or complexity while remaining solvable in a short interview."
    )
CODING_DOMAINS = [
    "DSA & Algorithms",
    "Data Analytics",
    "Machine Learning",
    "Deep Learning",
    "Data Engineering & Pipelines",
    "SQL & Databases",
]
LANGUAGES_BY_DOMAIN = {
    "DSA & Algorithms": ["Python", "C", "C++", "Java", "JavaScript"],
    "Data Analytics": ["Python", "SQL"],
    "Machine Learning": ["Python"],
    "Deep Learning": ["Python"],
    "Data Engineering & Pipelines": ["Python", "Java", "SQL"],
    "SQL & Databases": ["SQL"],
}


def initialize_state():
    defaults = {
        "messages": [],
        "questions_asked": 0,
        "follow_up_used": False,
        "status": "setup",
        "resume_text": "",
        "resume_focus": "Balanced",
        "interview_config": {},
        "evaluation": None,
        "evaluation_error": "",
        "interviewer_error": "",
        "last_action_error": "",
        "coding_challenges": [],
        "active_coding_challenge": None,
        "question_started_at": None,
        "elapsed_seconds_by_question": {},
        "history_saved": False,
        "history_evaluated": False,
        "history_session_id": None,
        "history_error": "",
        "sql_run_result": None,
        "sql_run_error": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_api_key():
    """Read the Groq key from the local .env file or Streamlit secrets."""
    env_file = Path(__file__).with_name(".env")
    file_values = dotenv_values(env_file)
    api_key = os.getenv("GROQ_API_KEY", "").strip() or str(
        file_values.get("GROQ_API_KEY") or ""
    ).strip()
    if api_key:
        return api_key
    try:
        return str(st.secrets["GROQ_API_KEY"]).strip()
    except Exception:
        return ""


def parse_json_response(response_text):
    """Parse JSON returned by Groq, tolerating optional Markdown fences."""
    text = (response_text or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[:-3].strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


def resume_context():
    text = st.session_state.interview_config.get("resume_text", "")
    if not text:
        text = st.session_state.get("resume_text", "")
    if not text:
        return "No resume was uploaded. Do not assume candidate experience not in the conversation."

    resume_focus = st.session_state.interview_config.get("resume_focus", "Balanced")
    focus_instruction = {
        "Balanced": "Use both projects and skills, balanced across both.",
        "Projects only": "Target project experience only; do not infer or emphasize skills outside the projects.",
        "Skills only": "Target listed skills only; do not make project-specific assumptions.",
    }.get(resume_focus, "Use both projects and skills, balanced across both.")
    return (
        f"Resume focus: {resume_focus}. {focus_instruction}\n"
        "Uploaded resume text (use only when relevant):\n"
        + text[:12000]
    )


def interviewer_settings_text():
    config = st.session_state.interview_config
    return (
        f"Target role: {config.get('role', 'Software Developer')}\n"
        f"Topic / round focus: {config.get('topic', 'CS Fundamentals: OS/CN/DSA')}\n"
        f"Focused sub-topic: {config.get('subtopic', 'Any topic')}\n"
        f"Feedback style: {config.get('feedback_style', 'Guided coaching')}\n"
        f"Difficulty: {config.get('difficulty', 'Beginner / Fresher')}\n"
        f"Difficulty calibration: {difficulty_guidance(config.get('difficulty', 'Beginner / Fresher'))}\n"
        f"Question limit: {config.get('question_limit', 5)}\n"
        f"Questions asked so far: {st.session_state.questions_asked}\n"
        f"Coding domain: {config.get('coding_domain', 'not applicable')}\n"
        f"Coding language: {config.get('coding_language', 'not applicable')}\n"
        f"A follow-up has already been used for the current question: "
        f"{st.session_state.follow_up_used}\n\n"
        f"{resume_context()}"
    )


def generate_interviewer_message(api_key, opening=False, action="answer"):
    """Ask Groq for an interview response and, for answers, immediate feedback."""
    chat_history = "\n".join(
        f"{message['role'].capitalize()}: {message['content']}"
        for message in st.session_state.messages
    )
    feedback_style = st.session_state.interview_config.get("feedback_style", "Guided coaching")
    if feedback_style == "Strict placement":
        style_instruction = (
            "Use strict placement-style evaluation: be direct, concise, and rigorous. "
            "Identify important gaps without excessive praise."
        )
    else:
        style_instruction = (
            "Use guided coaching: be supportive and constructive while still identifying "
            "specific gaps and a next improvement."
        )
    system_instruction = (
        "You are a realistic technical interviewer helping a third-year IT engineering "
        "student prepare for internships and campus placements. "
        + style_instruction
        + " Ask only one question at a time. Keep responses concise and natural. "
        "Briefly acknowledge the candidate's answer, then ask a relevant follow-up if it is "
        "vague or incomplete, or move to the next question. Ask at most one follow-up for "
        "a main question. If the candidate asks for a hint or says they do not know, offer "
        "a small hint before continuing. Refer to the uploaded resume only when relevant. "
        "Do not reveal a full answer while asking a question."
    ) + " Difficulty calibration: " + difficulty_guidance(
        st.session_state.interview_config.get("difficulty", "Beginner / Fresher")
    )
    feedback_schema = {
        "type": "object",
        "properties": {
            "message": {
                "type": "string",
                "description": "Concise interviewer response containing at most one question.",
            },
            "is_follow_up": {
                "type": "boolean",
                "description": "True only when asking a follow-up about the current main question.",
            },
        },
        "required": ["message", "is_follow_up"],
        "additionalProperties": False,
    }
    if action == "answer" and not opening:
        feedback_properties = {
            "good": {
                "type": "string",
                "description": "A specific positive observation about the candidate's answer.",
            },
            "missing": {
                "type": "string",
                "description": "A specific gap or next improvement.",
            },
            "sample_answer": {
                "type": "string",
                "description": "A concise stronger example answer.",
            },
        }
        if st.session_state.interview_config.get("learning_mode"):
            feedback_properties.update(
                {
                    "explanation": {
                        "type": "string",
                        "description": "A brief explanation of the central concept.",
                    },
                    "key_concepts": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Two to four important concepts.",
                    },
                    "resources": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Search queries for reputable learning resources, not invented URLs.",
                    },
                }
            )
        feedback_required = ["good", "missing", "sample_answer"]
        if st.session_state.interview_config.get("learning_mode"):
            feedback_required.extend(["explanation", "key_concepts", "resources"])
        feedback_schema["properties"]["feedback"] = {
            "type": "object",
            "properties": feedback_properties,
            "required": feedback_required,
            "additionalProperties": False,
        }
        feedback_schema["required"].append("feedback")
    if opening:
        task = "Begin the interview with the first question on the selected focus."
    elif action == "hint":
        task = "Give a small hint for the current question without revealing its answer."
    elif action == "skip":
        task = "Acknowledge the skipped question and ask the next question."
    else:
        task = (
            "Respond to the candidate's latest answer with brief feedback, then either ask "
            "one relevant follow-up or proceed to the next question."
        )
    system_instruction = (
        system_instruction
        + " Return only valid JSON matching this exact JSON schema: "
        + json.dumps(feedback_schema)
        + ". Do not use Markdown fences or extra keys."
    )
    prompt = (
        f"Interview setup:\n{interviewer_settings_text()}\n\n"
        f"Conversation so far:\n{chat_history or '(Interview is just starting.)'}\n\n"
        f"Task: {task}"
    )
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.5,
    )
    raw_text = response.choices[0].message.content or ""
    try:
        result = parse_json_response(raw_text)
    except json.JSONDecodeError as error:
        raise ValueError("Groq returned invalid JSON for the interviewer response.") from error
    if not isinstance(result, dict):
        raise ValueError("Groq returned an interviewer response that was not a JSON object.")
    message = result.get("message")
    is_follow_up = result.get("is_follow_up")
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Groq returned an empty interviewer response.")
    if not isinstance(is_follow_up, bool):
        raise ValueError("Groq returned an invalid follow-up indicator.")
    feedback = None
    if action == "answer" and not opening:
        raw_feedback = result.get("feedback")
        if not isinstance(raw_feedback, dict):
            raise ValueError("Groq's interviewer response is missing answer feedback.")
        feedback_fields = ["good", "missing", "sample_answer"]
        if st.session_state.interview_config.get("learning_mode"):
            feedback_fields.extend(["explanation", "key_concepts", "resources"])
        for field in ("good", "missing", "sample_answer", "explanation"):
            if field in feedback_fields and not isinstance(raw_feedback.get(field), str):
                raise ValueError(f"Groq's answer feedback is missing a valid {field}.")
        feedback = {
            field: raw_feedback[field]
            for field in ("good", "missing", "sample_answer")
        }
        if st.session_state.interview_config.get("learning_mode"):
            for field in ("key_concepts", "resources"):
                values = raw_feedback[field]
                if not isinstance(values, list) or not all(
                    isinstance(value, str) for value in values
                ):
                    raise ValueError(f"Groq's answer feedback contains invalid {field}.")
            feedback.update(
                {
                    "explanation": raw_feedback["explanation"],
                    "key_concepts": raw_feedback["key_concepts"][:4],
                    "resources": raw_feedback["resources"][:3],
                }
            )
    return message, is_follow_up, feedback


def current_coding_challenge():
    return st.session_state.active_coding_challenge


def generate_coding_challenge(api_key):
    """Generate a role-aware coding problem for the selected domain and language."""
    config = st.session_state.interview_config
    domain = config.get("coding_domain", "DSA & Algorithms")
    language = config.get("coding_language", "Python")
    level_guidance = coding_difficulty_guidance(
        config.get("difficulty", "Beginner / Fresher"), domain
    )
    challenge_schema = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "prompt": {"type": "string"},
            "hint": {"type": "string"},
            "starter_code": {"type": "string"},
            "tests": {
                "type": "array",
                "minItems": 2,
                "maxItems": 4,
                "items": {
                    "type": "object",
                    "properties": {
                        "input": {"type": "string"},
                        "expected": {"type": "string"},
                    },
                    "required": ["input", "expected"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["title", "prompt", "hint", "starter_code", "tests"],
        "additionalProperties": False,
    }
    if domain == "SQL & Databases":
        challenge_schema["properties"]["setup_sql"] = {"type": "string"}
        challenge_schema["required"].append("setup_sql")
    prompt = f"""Create one practical coding interview exercise for a third-year IT engineering student.

Target role: {config.get('role', 'Software Developer')}
Practice domain: {domain}
Required language: {language}
Difficulty: {config.get('difficulty', 'Beginner / Fresher')}
Focused sub-topic: {config.get('subtopic', 'Any topic')}
Difficulty requirements: {level_guidance}

Requirements:
- The problem must genuinely practice the selected domain, not a generic coding puzzle unless DSA is selected.
- Use syntax, input/output expectations, and starter code that match the selected language.
- For data analytics or machine learning, make it a small self-contained coding task; avoid external packages unless the prompt supplies them.
- For SQL, provide a short table schema and ask for a query; starter_code should be a SQL comment inviting the candidate to write the query.
- For SQL & Databases, include setup_sql with only CREATE TABLE and INSERT statements that create the sample data used by the problem.
- Include a small hint and 2-4 illustrative test cases. Tests must be a JSON list of objects with "input" and "expected" strings.
- Do not include the solution in the prompt, hint, or starter code.
- For beginner exercises, use plain language and briefly explain any necessary technical term.
- Keep the problem solvable within about 10 minutes.

Return only valid JSON matching this schema:
{json.dumps(challenge_schema)}
"""
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "You design clear, correct coding interview exercises. Return valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.7,
    )
    try:
        result = parse_json_response(response.choices[0].message.content or "")
    except json.JSONDecodeError as error:
        raise ValueError("Groq returned invalid JSON for the coding challenge.") from error
    if not isinstance(result, dict):
        raise ValueError("Groq returned a coding challenge that was not a JSON object.")
    text_fields = ("title", "prompt", "hint", "starter_code")
    for field in text_fields:
        if not isinstance(result.get(field), str) or not result[field].strip():
            raise ValueError(f"Groq's coding challenge is missing a valid {field}.")
    raw_tests = result.get("tests")
    if not isinstance(raw_tests, list) or not 2 <= len(raw_tests) <= 4:
        raise ValueError("Groq's coding challenge must include 2 to 4 test cases.")
    tests = []
    for test in raw_tests:
        if (
            not isinstance(test, dict)
            or not isinstance(test.get("input"), str)
            or not isinstance(test.get("expected"), str)
        ):
            raise ValueError("Groq returned a coding challenge with an invalid test case.")
        tests.append((test["input"], test["expected"]))
    setup_sql = ""
    if domain == "SQL & Databases":
        setup_sql = result.get("setup_sql")
        if not isinstance(setup_sql, str) or not setup_sql.strip():
            raise ValueError("Groq's SQL challenge must include valid sample setup SQL.")
    challenge = {
        "title": result["title"],
        "prompt": result["prompt"],
        "hint": result["hint"],
        "starter_code": result["starter_code"],
        "tests": tests,
        "language": language,
        "domain": domain,
        "setup_sql": setup_sql,
    }
    return challenge


def add_coding_challenge(api_key, replace_current=False):
    question_limit = st.session_state.interview_config.get("question_limit", 5)
    if not replace_current:
        if st.session_state.questions_asked > question_limit:
            return
        if len(st.session_state.coding_challenges) >= st.session_state.questions_asked:
            return
    challenge = generate_coding_challenge(api_key)
    st.session_state.active_coding_challenge = challenge
    if replace_current and st.session_state.coding_challenges:
        st.session_state.coding_challenges[-1] = challenge
        last_challenge_index = next(
            (
                index
                for index in range(len(st.session_state.messages) - 1, -1, -1)
                if st.session_state.messages[index].get("challenge")
            ),
            None,
        )
        if last_challenge_index is not None:
            del st.session_state.messages[last_challenge_index:]
    else:
        st.session_state.coding_challenges.append(challenge)
    st.session_state.question_started_at = time.time()
    st.session_state.sql_run_result = None
    st.session_state.sql_run_error = ""
    content = (
        f"### {challenge['title']}\n\n"
        f"**{challenge['domain']} · {challenge['language']}**\n\n"
        f"{challenge['prompt']}"
    )
    st.session_state.messages.append(
        {"role": "assistant", "content": content, "challenge": challenge}
    )


def generate_evaluation(api_key):
    """Request and normalize the final structured interview evaluation."""
    transcript = "\n".join(
        f"{message['role'].capitalize()}: {message['content']}"
        for message in st.session_state.messages
    )
    config = st.session_state.interview_config
    prompt = f"""Evaluate this mock interview fairly for an internship or campus-placement candidate.

Interview setup:
- Target role: {config.get('role')}
- Topic / round focus: {config.get('topic')}
- Focused sub-topic: {config.get('subtopic', 'Any topic')}
- Difficulty calibration: {difficulty_guidance(config.get('difficulty', 'Beginner / Fresher'))}
- Coding domain: {config.get('coding_domain', '—')}
- Coding language: {config.get('coding_language', '—')}
- Difficulty: {config.get('difficulty')}
- Feedback style: {config.get('feedback_style', 'Guided coaching')}
- Resume context: {resume_context()}

Transcript:
{transcript}

Return ONLY valid JSON with exactly these fields and types:
{{
    "overall_score": integer from 0 to 10,
    "communication_score": integer from 0 to 10,
    "technical_depth_score": integer from 0 to 10,
    "strengths": array of 2 or 3 concise strings,
    "areas_to_improve": array of 2 or 3 concise strings,
    "sample_better_answer": a concise example improving the candidate's weakest answer
}}
Base the scores and feedback on the candidate's actual answers. Be constructive and specific.
"""
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an experienced interviewer and coach. Provide honest, constructive "
                    "feedback. Output only the requested JSON object, with no Markdown fences."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )
    try:
        report = parse_json_response(response.choices[0].message.content or "")
    except json.JSONDecodeError as error:
        raise ValueError("Groq returned invalid JSON for the final evaluation.") from error
    if not isinstance(report, dict):
        raise ValueError("Groq returned an evaluation that was not a JSON object.")
    for score_name in (
        "overall_score",
        "communication_score",
        "technical_depth_score",
    ):
        try:
            score = int(report[score_name])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Groq's evaluation is missing a valid {score_name}.") from error
        report[score_name] = max(0, min(10, score))
    for list_name in ("strengths", "areas_to_improve"):
        value = report.get(list_name)
        if (
            not isinstance(value, list)
            or not 2 <= len(value) <= 3
            or not all(isinstance(item, str) for item in value)
        ):
            raise ValueError(f"Groq's evaluation contains an invalid {list_name} list.")
        report[list_name] = value
    if not isinstance(report.get("sample_better_answer"), str) or not report[
        "sample_better_answer"
    ].strip():
        raise ValueError("Groq's evaluation is missing a valid sample better answer.")
    return report


def finish_interview(api_key):
    st.session_state.status = "completed"
    record_elapsed_for_current_question()
    st.session_state.evaluation_error = ""
    try:
        st.session_state.evaluation = generate_evaluation(api_key)
    except Exception as error:
        st.session_state.evaluation = None
        st.session_state.evaluation_error = str(error)
        save_completed_session()
        return
    save_completed_session()


def record_elapsed_for_current_question():
    started_at = st.session_state.get("question_started_at")
    if started_at is None:
        return 0
    question_number = str(st.session_state.questions_asked)
    elapsed = max(0, int(time.time() - started_at))
    elapsed_by_question = st.session_state.elapsed_seconds_by_question
    elapsed_by_question[question_number] = elapsed_by_question.get(question_number, 0) + elapsed
    st.session_state.question_started_at = None
    return elapsed


def save_completed_session():
    has_evaluation = bool(st.session_state.evaluation)
    if st.session_state.history_saved and (
        not has_evaluation or st.session_state.history_evaluated
    ):
        return
    config = st.session_state.interview_config
    report = st.session_state.evaluation
    focus_area = (
        config.get("coding_domain")
        if config.get("practice_type") == "Coding practice"
        else config.get("subtopic")
        if config.get("subtopic") and not config.get("subtopic", "").startswith("Any ")
        else config.get("topic")
    )
    entry = {
        "session_id": st.session_state.history_session_id,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "role": config.get("role", ""),
        "practice_type": config.get("practice_type", ""),
        "topic": config.get("topic", ""),
        "subtopic": config.get("subtopic", ""),
        "coding_domain": config.get("coding_domain", ""),
        "focus_area": focus_area or config.get("topic", ""),
        "coding_language": config.get("coding_language", ""),
        "difficulty": config.get("difficulty", ""),
        "questions_answered": sum(
            1
            for message in st.session_state.messages
            if message["role"] == "user" and not message["content"].startswith("[Skipped")
        ),
        "overall_score": report.get("overall_score"),
        "communication_score": report.get("communication_score"),
        "technical_depth_score": report.get("technical_depth_score"),
        "strengths": report.get("strengths", []),
        "areas_to_improve": report.get("areas_to_improve", []),
    }
    try:
        save_history_entry(entry)
        st.session_state.history_saved = True
        st.session_state.history_evaluated = has_evaluation
        st.session_state.history_error = ""
    except (OSError, json.JSONDecodeError, ValueError) as error:
        st.session_state.history_error = str(error)


def find_weakest_history_area(history):
    grouped_scores = {}
    for entry in history:
        if not isinstance(entry, dict):
            continue
        focus_area = (
            entry.get("focus_area")
            or entry.get("coding_domain")
            or entry.get("subtopic")
            or entry.get("topic")
            or "General"
        )
        role = entry.get("role", "Software Developer")
        key = (role, focus_area, entry.get("practice_type", "Interview questions"))
        try:
            score = float(entry.get("overall_score", 0))
        except (TypeError, ValueError):
            continue
        grouped_scores.setdefault(key, []).append((score, entry))
    if not grouped_scores:
        return None
    weakest_key = min(
        grouped_scores,
        key=lambda key: sum(score for score, _ in grouped_scores[key])
        / len(grouped_scores[key]),
    )
    return min(grouped_scores[weakest_key], key=lambda item: item[0])[1]


def start_session(config, api_key):
    st.session_state.messages = []
    st.session_state.questions_asked = 1
    st.session_state.follow_up_used = False
    st.session_state.coding_challenges = []
    st.session_state.active_coding_challenge = None
    st.session_state.evaluation = None
    st.session_state.evaluation_error = ""
    st.session_state.interviewer_error = ""
    st.session_state.last_action_error = ""
    st.session_state.elapsed_seconds_by_question = {}
    st.session_state.question_started_at = None
    st.session_state.history_saved = False
    st.session_state.history_evaluated = False
    st.session_state.history_session_id = str(uuid.uuid4())
    st.session_state.history_error = ""
    st.session_state.interview_config = config
    try:
        if config.get("practice_type") == "Coding practice":
            add_coding_challenge(api_key)
        else:
            opening, _, _ = generate_interviewer_message(api_key, opening=True)
            st.session_state.messages.append({"role": "assistant", "content": opening})
            st.session_state.question_started_at = time.time()
        st.session_state.status = "in_progress"
    except Exception:
        st.session_state.status = "setup"
        raise


def run_sql_sample(setup_sql, candidate_sql):
    if len(setup_sql) > 12000:
        raise ValueError("The sample SQL setup is too large to run.")
    if not re.match(
        r"(?is)^\s*(?:(?:--[^\n]*(?:\n|$))|(?:/\*.*?\*/\s*))*\s*(SELECT|WITH)\b",
        candidate_sql,
    ):
        raise ValueError("Only a single read-only SELECT query can be run.")
    connection = sqlite3.connect(":memory:")
    try:
        connection.set_progress_handler(
            lambda: int(time.monotonic() > query_deadline), 1000
        )
        query_deadline = time.monotonic() + 2
        setup_actions = {
            sqlite3.SQLITE_CREATE_TABLE,
            sqlite3.SQLITE_INSERT,
            sqlite3.SQLITE_UPDATE,
            sqlite3.SQLITE_TRANSACTION,
            sqlite3.SQLITE_READ,
            sqlite3.SQLITE_SELECT,
        }

        def authorize_setup(action, *arguments):
            if action == sqlite3.SQLITE_UPDATE and arguments[0] != "sqlite_master":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK if action in setup_actions else sqlite3.SQLITE_DENY

        connection.set_authorizer(authorize_setup)
        connection.executescript(setup_sql)

        query_actions = {
            sqlite3.SQLITE_SELECT,
            sqlite3.SQLITE_READ,
            sqlite3.SQLITE_FUNCTION,
            sqlite3.SQLITE_RECURSIVE,
        }

        def authorize_query(action, *arguments):
            function_name = arguments[1]
            if action == sqlite3.SQLITE_FUNCTION and str(function_name).lower() == "load_extension":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK if action in query_actions else sqlite3.SQLITE_DENY

        connection.set_authorizer(authorize_query)
        query_deadline = time.monotonic() + 2
        cursor = connection.execute(candidate_sql)
        columns = [column[0] for column in cursor.description or []]
        rows = cursor.fetchmany(501)
        return {"columns": columns, "rows": rows[:500], "truncated": len(rows) > 500}
    finally:
        connection.close()


@st.fragment(run_every="1s")
def render_question_timer():
    if st.session_state.status != "in_progress":
        return
    started_at = st.session_state.get("question_started_at")
    if started_at is not None:
        question_number = str(st.session_state.questions_asked)
        previous_elapsed = st.session_state.elapsed_seconds_by_question.get(
            question_number, 0
        )
        elapsed = previous_elapsed + max(0, int(time.time() - started_at))
        st.caption(
            f"Time on this question: {elapsed // 60}m {elapsed % 60:02d}s"
        )


def handle_candidate_answer(api_key, answer):
    elapsed = record_elapsed_for_current_question()
    user_message = {"role": "user", "content": answer, "elapsed_seconds": elapsed}
    if st.session_state.interview_config.get("topic") == "Coding practice":
        user_message["challenge"] = current_coding_challenge()
    st.session_state.messages.append(user_message)
    question_limit = st.session_state.interview_config.get("question_limit", 5)
    try:
        if st.session_state.interview_config.get("topic") == "Coding practice":
            challenge = current_coding_challenge()
            message, _, feedback = generate_coding_feedback(api_key, answer, challenge)
            user_message["feedback"] = feedback
            if st.session_state.questions_asked < question_limit:
                st.session_state.questions_asked = min(
                    question_limit, st.session_state.questions_asked + 1
                )
                add_coding_challenge(api_key)
            else:
                st.session_state.messages.append({"role": "assistant", "content": message})
                finish_interview(api_key)
        else:
            message, is_follow_up, feedback = generate_interviewer_message(api_key)
            user_message["feedback"] = feedback
            follow_up_message = is_follow_up and not st.session_state.follow_up_used
            if st.session_state.questions_asked >= question_limit:
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": message,
                        "is_follow_up": follow_up_message,
                    }
                )
                finish_interview(api_key)
            else:
                if follow_up_message:
                    st.session_state.follow_up_used = True
                    st.session_state.question_started_at = time.time()
                else:
                    st.session_state.questions_asked = min(
                        question_limit, st.session_state.questions_asked + 1
                    )
                    st.session_state.follow_up_used = False
                    st.session_state.question_started_at = time.time()
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": message,
                        "is_follow_up": follow_up_message,
                    }
                )
        st.session_state.interviewer_error = ""
    except Exception as error:
        st.session_state.interviewer_error = str(error)
        if st.session_state.status == "in_progress":
            st.session_state.question_started_at = time.time()


def respond_to_latest_answer(api_key):
    try:
        latest_answer = st.session_state.messages[-1]
        if st.session_state.interview_config.get("topic") == "Coding practice":
            challenge = current_coding_challenge()
            message, _, feedback = generate_coding_feedback(
                api_key, latest_answer["content"], challenge
            )
            latest_answer["feedback"] = feedback
            if st.session_state.questions_asked >= st.session_state.interview_config.get("question_limit", 5):
                st.session_state.messages.append({"role": "assistant", "content": message})
                finish_interview(api_key)
            else:
                question_limit = st.session_state.interview_config.get("question_limit", 5)
                st.session_state.questions_asked = min(
                    question_limit, st.session_state.questions_asked + 1
                )
                add_coding_challenge(api_key)
            st.session_state.interviewer_error = ""
            return
        message, is_follow_up, feedback = generate_interviewer_message(api_key)
        if st.session_state.messages and feedback:
            st.session_state.messages[-1]["feedback"] = feedback
        question_limit = st.session_state.interview_config.get("question_limit", 5)
        follow_up_message = is_follow_up and not st.session_state.follow_up_used
        if st.session_state.questions_asked >= question_limit:
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": message,
                    "is_follow_up": follow_up_message,
                }
            )
            finish_interview(api_key)
        elif follow_up_message:
            st.session_state.follow_up_used = True
            st.session_state.question_started_at = time.time()
        else:
            st.session_state.questions_asked = min(
                question_limit, st.session_state.questions_asked + 1
            )
            st.session_state.follow_up_used = False
            st.session_state.question_started_at = time.time()
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": message,
                "is_follow_up": follow_up_message,
            }
        )
        st.session_state.interviewer_error = ""
    except Exception as error:
        st.session_state.interviewer_error = str(error)
        if st.session_state.status == "in_progress":
            st.session_state.question_started_at = time.time()


def generate_coding_feedback(api_key, source_code, challenge):
    """Assess code and visible test cases without executing candidate code."""
    language = challenge["language"]
    domain = challenge["domain"]
    tests = "\n".join(f"Input: {case[0]} | Expected: {case[1]}" for case in challenge["tests"])
    learning_mode = st.session_state.interview_config.get("learning_mode", False)
    learning_instructions = (
        'In "feedback", also include "explanation" (short concept explanation), '
        '"key_concepts" (2-4 strings), and "resources" (1-3 concise search queries '
        "for reputable learning resources; do not invent URLs)."
        if learning_mode
        else ""
    )
    feedback_style = st.session_state.interview_config.get("feedback_style", "Guided coaching")
    style_guidance = (
        "Use strict placement-style evaluation: be direct, concise, and rigorous, with little praise."
        if feedback_style == "Strict placement"
        else "Use supportive guided coaching and give a specific next improvement."
    )
    prompt = f"""Review a student's {language} solution for this coding interview problem.

Practice domain: {domain}
Focused sub-topic: {st.session_state.interview_config.get('subtopic', 'Any topic')}
Difficulty: {st.session_state.interview_config.get('difficulty', 'Beginner / Fresher')}
Difficulty guidance: {difficulty_guidance(st.session_state.interview_config.get('difficulty', 'Beginner / Fresher'))}
Problem: {challenge['title']}
{challenge['prompt']}

Visible test cases:
{tests}

Candidate code:
```{language.lower()}
{source_code}
```

{style_guidance} Assess fairly at the selected level. For a beginner solution, focus on correctness of the core idea and explain one clear next step; do not expect advanced optimization. Do not claim tests were run. Reason through the examples. Return only JSON with keys:
"message" (short next interviewer prompt), "is_follow_up" (false), and "feedback" with
"good", "missing", "sample_answer". Mention likely correctness, edge cases, and complexity
where useful for the selected level. Avoid unexplained complexity jargon for beginners. The sample answer must use {language}. {learning_instructions}
"""
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": f"You are a supportive {language} coding interviewer with expertise in {domain}. Output valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )
    try:
        result = parse_json_response(response.choices[0].message.content or "")
    except json.JSONDecodeError as error:
        raise ValueError("Groq returned invalid JSON for coding feedback.") from error
    if not isinstance(result, dict):
        raise ValueError("Groq returned coding feedback that was not a JSON object.")
    message = result.get("message")
    feedback = result.get("feedback")
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Groq returned an empty coding feedback message.")
    if not isinstance(feedback, dict):
        raise ValueError("Groq's coding feedback is missing its feedback object.")
    for field in ("good", "missing", "sample_answer"):
        if not isinstance(feedback.get(field), str):
            raise ValueError(f"Groq's coding feedback is missing a valid {field}.")
    normalized_feedback = {
        "good": feedback["good"],
        "missing": feedback["missing"],
        "sample_answer": feedback["sample_answer"],
    }
    if learning_mode:
        if not isinstance(feedback.get("explanation"), str):
            raise ValueError("Groq's coding feedback is missing a valid explanation.")
        concepts = feedback.get("key_concepts")
        resources = feedback.get("resources")
        if not isinstance(concepts, list) or not all(
            isinstance(item, str) for item in concepts
        ):
            raise ValueError("Groq's coding feedback contains invalid key concepts.")
        if not isinstance(resources, list) or not all(
            isinstance(item, str) for item in resources
        ):
            raise ValueError("Groq's coding feedback contains invalid resources.")
        normalized_feedback.update(
            {
                "explanation": feedback["explanation"],
                "key_concepts": concepts[:4],
                "resources": resources[:3],
            }
        )
    return (
        message,
        False,
        normalized_feedback,
    )


def request_question_action(api_key, action):
    if action == "skip":
        elapsed = record_elapsed_for_current_question()
        if st.session_state.questions_asked >= st.session_state.interview_config.get("question_limit", 5):
            st.session_state.messages.append(
                {
                    "role": "user",
                    "content": "[Skipped the final question]",
                    "elapsed_seconds": elapsed,
                    "challenge": current_coding_challenge()
                    if st.session_state.interview_config.get("topic") == "Coding practice"
                    else None,
                }
            )
            finish_interview(api_key)
            return
        st.session_state.messages.append(
            {
                "role": "user",
                "content": "[Skipped this question]",
                "elapsed_seconds": elapsed,
            }
        )
        question_limit = st.session_state.interview_config.get("question_limit", 5)
        st.session_state.questions_asked = min(
            question_limit, st.session_state.questions_asked + 1
        )
        st.session_state.follow_up_used = False
        st.session_state.question_started_at = time.time()
        if st.session_state.interview_config.get("topic") == "Coding practice":
            add_coding_challenge(api_key)
            return
    if st.session_state.interview_config.get("topic") == "Coding practice":
        try:
            if action == "hint":
                challenge = current_coding_challenge()
                if challenge is None:
                    raise RuntimeError("There is no active coding challenge to hint.")
                st.session_state.messages.append(
                    {"role": "assistant", "content": f"Hint: {challenge['hint']}"}
                )
            elif action == "retry":
                add_coding_challenge(api_key, replace_current=True)
            st.session_state.last_action_error = ""
        except Exception as error:
            st.session_state.last_action_error = str(error)
        return
    try:
        message, _, _ = generate_interviewer_message(api_key, action=action)
        st.session_state.messages.append({"role": "assistant", "content": message})
        st.session_state.last_action_error = ""
    except Exception as error:
        st.session_state.last_action_error = str(error)


def build_download_text():
    config = st.session_state.interview_config
    lines = [
        "# Interview practice — Transcript & Feedback",
        "",
        f"- Target role: {config.get('role', '—')}",
        f"- Focus: {config.get('topic', '—')}",
        f"- Difficulty: {config.get('difficulty', '—')}",
        "",
        "## Transcript",
        "",
    ]
    for message in st.session_state.messages:
        label = "Interviewer" if message["role"] == "assistant" else "Candidate"
        challenge = message.get("challenge")
        if challenge and message["role"] == "assistant":
            language = challenge.get("language", "")
            lines.extend(
                [
                    f"### Coding problem: {challenge.get('title', 'Coding challenge')}",
                    "",
                    f"**{challenge.get('domain', 'Coding')} · {language}**",
                    "",
                    challenge.get("prompt", ""),
                    "",
                    "**Starter code**",
                    "",
                    f"```{language.lower()}",
                    challenge.get("starter_code", ""),
                    "```",
                    "",
                ]
            )
        elif challenge and message["role"] == "user":
            language = challenge.get("language", "")
            lines.extend(
                [
                    "**Candidate submission**",
                    "",
                    f"```{language.lower()}",
                    message["content"],
                    "```",
                    "",
                ]
            )
        else:
            lines.extend([f"**{label}:** {message['content']}", ""])
        if message.get("elapsed_seconds") is not None:
            elapsed = message["elapsed_seconds"]
            lines.extend([f"*Time on question: {elapsed // 60}m {elapsed % 60:02d}s*", ""])
        feedback = message.get("feedback")
        if feedback:
            lines.extend(
                [
                    "**Answer feedback**",
                    f"- What went well: {feedback.get('good', '')}",
                    f"- What to improve: {feedback.get('missing', '')}",
                    f"- Stronger example: {feedback.get('sample_answer', '')}",
                    "",
                ]
            )
            if feedback.get("explanation"):
                lines.extend(
                    [
                        "**Learning notes**",
                        feedback["explanation"],
                        "Key concepts: " + ", ".join(feedback.get("key_concepts", [])),
                        "Resource searches: " + "; ".join(feedback.get("resources", [])),
                        "",
                    ]
                )
    report = st.session_state.evaluation
    if report:
        lines.extend(
            [
                "## Evaluation",
                "",
                f"- Overall score: {report['overall_score']}/10",
                f"- Communication: {report['communication_score']}/10",
                f"- Technical depth: {report['technical_depth_score']}/10",
                "",
                "### Strengths",
            ]
        )
        lines.extend(f"- {item}" for item in report["strengths"])
        lines.extend(["", "### Areas to improve"])
        lines.extend(f"- {item}" for item in report["areas_to_improve"])
        lines.extend(["", "### Sample better answer", "", report["sample_better_answer"]])
    return "\n".join(lines).strip() + "\n"


def build_share_summary():
    config = st.session_state.interview_config
    report = st.session_state.evaluation or {}
    answers_count = sum(
        1
        for message in st.session_state.messages
        if message["role"] == "user" and not message["content"].startswith("[Skipped")
    )
    lines = [
        "# Interview practice summary",
        "",
        f"- Role: {config.get('role', '—')}",
        f"- Focus: {config.get('topic', '—')}",
        f"- Difficulty: {config.get('difficulty', '—')}",
        f"- Learning mode: {'On' if config.get('learning_mode') else 'Off'}",
        f"- Questions answered: {answers_count}",
    ]
    if report:
        lines.extend(
            [
                f"- Overall score: {report['overall_score']}/10",
                f"- Communication: {report['communication_score']}/10",
                f"- Technical depth: {report['technical_depth_score']}/10",
                "",
                "## Strengths",
                *[f"- {item}" for item in report["strengths"]],
                "",
                "## Next steps",
                *[f"- {item}" for item in report["areas_to_improve"]],
            ]
        )
    return "\n".join(lines)


def build_download_pdf():
    """Create a PDF report in memory; submitted code is never executed."""
    config = st.session_state.interview_config
    report = st.session_state.evaluation or {}
    output = BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=letter,
        rightMargin=0.7 * inch,
        leftMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title="Interview practice report",
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            textColor=colors.HexColor("#1D4ED8"),
            alignment=TA_LEFT,
            spaceAfter=12,
        )
    )
    styles.add(ParagraphStyle(name="ReportBody", parent=styles["BodyText"], leading=15, spaceAfter=6))
    story = [
        Paragraph("Interview practice report", styles["ReportTitle"]),
        Paragraph(
            escape(f"{config.get('role', '—')} | {config.get('topic', '—')} | {config.get('difficulty', '—')}"),
            styles["ReportBody"],
        ),
        Spacer(1, 10),
    ]
    if report:
        story.append(Paragraph("Evaluation", styles["Heading2"]))
        for label, key in (
            ("Overall score", "overall_score"),
            ("Communication", "communication_score"),
            ("Technical depth", "technical_depth_score"),
        ):
            story.append(Paragraph(escape(f"{label}: {report.get(key, 0)}/10"), styles["ReportBody"]))
        for heading, key in (("Strengths", "strengths"), ("Areas to improve", "areas_to_improve")):
            story.append(Paragraph(heading, styles["Heading2"]))
            for item in report.get(key, []):
                story.append(Paragraph(f"• {escape(str(item))}", styles["ReportBody"]))
        story.append(Paragraph("Sample stronger answer", styles["Heading2"]))
        story.append(Paragraph(escape(str(report.get("sample_better_answer", ""))), styles["ReportBody"]))

    story.append(Paragraph("Transcript and answer feedback", styles["Heading2"]))
    for message in st.session_state.messages:
        label = "Interviewer" if message["role"] == "assistant" else "Candidate"
        challenge = message.get("challenge")
        if challenge and message["role"] == "assistant":
            story.append(
                Paragraph(
                    escape(f"Coding problem: {challenge.get('title', 'Coding challenge')}"),
                    styles["Heading3"],
                )
            )
            story.append(
                Paragraph(
                    escape(str(challenge.get("prompt", ""))).replace("\n", "<br/>"),
                    styles["ReportBody"],
                )
            )
            story.append(Paragraph("Starter code", styles["Heading4"]))
            story.append(
                Preformatted(
                    escape(str(challenge.get("starter_code", ""))),
                    styles["Code"],
                )
            )
        elif challenge and message["role"] == "user":
            story.append(Paragraph("Candidate submission", styles["Heading4"]))
            story.append(
                Preformatted(escape(str(message["content"])), styles["Code"])
            )
        else:
            content = escape(str(message["content"])).replace("\n", "<br/>")
            story.append(Paragraph(f"<b>{label}:</b> {content}", styles["ReportBody"]))
        if message.get("elapsed_seconds") is not None:
            elapsed = message["elapsed_seconds"]
            story.append(
                Paragraph(
                    escape(f"Time on question: {elapsed // 60}m {elapsed % 60:02d}s"),
                    styles["ReportBody"],
                )
            )
        feedback = message.get("feedback")
        if feedback:
            for heading, key in (("Good", "good"), ("Improve", "missing"), ("Example", "sample_answer")):
                story.append(
                    Paragraph(
                        f"<b>{heading}:</b> {escape(str(feedback.get(key, '')))}",
                        styles["ReportBody"],
                    )
                )
            if feedback.get("explanation"):
                story.append(Paragraph("<b>Learning notes</b>", styles["ReportBody"]))
                story.append(Paragraph(escape(feedback["explanation"]), styles["ReportBody"]))
                concepts = ", ".join(feedback.get("key_concepts", []))
                story.append(Paragraph(f"<b>Key concepts:</b> {escape(concepts)}", styles["ReportBody"]))
                resources = "; ".join(feedback.get("resources", []))
                story.append(Paragraph(f"<b>Resource searches:</b> {escape(resources)}", styles["ReportBody"]))
    document.build(story)
    output.seek(0)
    return output.getvalue()


def render_progress_overview(history, history_frame, api_key, learning_mode, feedback_style):
    scored_sessions = history_frame.dropna(subset=["overall_score"])
    metrics = st.columns(4, gap="medium")
    metrics[0].metric("Completed rounds", len(history_frame), border=True, height="stretch")
    for metric_index, (column, label) in enumerate(
        (
            ("overall_score", "Average overall"),
            ("communication_score", "Average communication"),
            ("technical_depth_score", "Average technical"),
        ),
        start=1,
    ):
        average = scored_sessions[column].mean()
        value = f"{average:.1f}/10" if pd.notna(average) else "—"
        metrics[metric_index].metric(
            label, value, border=True, height="stretch"
        )

    st.subheader("Average scores by focus")
    score_columns = [
        "overall_score",
        "communication_score",
        "technical_depth_score",
    ]
    average_scores = (
        history_frame.groupby("focus_area", as_index=False)[score_columns]
        .mean()
        .round(1)
        .rename(
            columns={
                "focus_area": "Practice focus",
                "overall_score": "Overall / 10",
                "communication_score": "Communication / 10",
                "technical_depth_score": "Technical / 10",
            }
        )
    )
    st.dataframe(
        average_scores,
        hide_index=True,
        alt="Average interview scores for each practice focus",
    )
    score_timeline = history_frame.dropna(
        subset=["completed_at", "overall_score"]
    ).sort_values("completed_at")
    if not score_timeline.empty:
        st.line_chart(
            score_timeline,
            x="completed_at",
            y="overall_score",
            x_label="Completed",
            y_label="Overall score / 10",
            alt="Overall interview scores over time",
        )

    weakest = find_weakest_history_area(history)
    if weakest:
        weak_focus = (
            weakest.get("focus_area")
            or weakest.get("coding_domain")
            or weakest.get("subtopic")
            or weakest.get("topic")
            or "General"
        )
        with st.container(border=True):
            st.subheader("Suggested next drill", icon=":material/target:")
            st.caption(
                f"Lowest-scoring focus: {weakest.get('role', 'Software Developer')} · {weak_focus}"
            )
            if st.button(
                "Drill my weakest area",
                icon=":material/arrow_forward:",
                type="primary",
                width="stretch",
            ):
                if not api_key:
                    st.error("Configure GROQ_API_KEY before starting a drill round.")
                else:
                    drill_practice_type = weakest.get(
                        "practice_type", "Interview questions"
                    )
                    is_coding = (
                        drill_practice_type == "Coding practice"
                        or weakest.get("topic") == "Coding practice"
                    )
                    drill_domain = (
                        weakest.get("coding_domain", "") if is_coding else ""
                    )
                    if is_coding and drill_domain not in CODING_DOMAINS:
                        drill_domain = (
                            weak_focus
                            if weak_focus in CODING_DOMAINS
                            else "DSA & Algorithms"
                        )
                    drill_topic = (
                        "Coding practice"
                        if is_coding
                        else weakest.get("topic", TOPICS[0])
                    )
                    drill_options = get_subtopic_options(
                        "Coding practice" if is_coding else "Interview questions",
                        drill_topic,
                        drill_domain,
                    )
                    drill_subtopic = weakest.get("subtopic", "")
                    if drill_options and drill_subtopic not in drill_options:
                        drill_subtopic = (
                            weak_focus if weak_focus in drill_options else drill_options[0]
                        )
                    languages = LANGUAGES_BY_DOMAIN.get(drill_domain, [])
                    drill_language = weakest.get("coding_language", "")
                    if is_coding and drill_language not in languages:
                        drill_language = languages[0]
                    drill_config = {
                        "role": weakest.get("role", ROLES[0]),
                        "practice_type": (
                            "Coding practice"
                            if is_coding
                            else "Interview questions"
                        ),
                        "topic": drill_topic,
                        "subtopic": drill_subtopic,
                        "difficulty": weakest.get("difficulty", DIFFICULTIES[0]),
                        "question_limit": 3,
                        "resume_text": st.session_state.get("resume_text", ""),
                        "resume_focus": st.session_state.get(
                            "resume_focus", "Balanced"
                        ),
                        "learning_mode": learning_mode,
                        "feedback_style": feedback_style or "Guided coaching",
                        "coding_domain": drill_domain,
                        "coding_language": drill_language,
                    }
                    try:
                        start_session(drill_config, api_key)
                        st.rerun()
                    except Exception as error:
                        st.error(f"Could not start the drill round: {error}")


def render_history_table(history_frame):
    display_columns = [
        "completed_at",
        "role",
        "focus_area",
        "questions_answered",
        "overall_score",
        "communication_score",
        "technical_depth_score",
    ]
    history_display = history_frame[display_columns].copy()
    history_display["completed_at"] = history_display["completed_at"].dt.strftime(
        "%Y-%m-%d %H:%M UTC"
    )
    history_display = history_display.rename(
        columns={
            "completed_at": "Completed",
            "role": "Role",
            "focus_area": "Practice focus",
            "questions_answered": "Questions answered",
            "overall_score": "Overall / 10",
            "communication_score": "Communication / 10",
            "technical_depth_score": "Technical / 10",
        }
    )
    st.dataframe(
        history_display.sort_values("Completed", ascending=False),
        hide_index=True,
        alt="Completed practice rounds and their scores",
    )


st.set_page_config(page_title="Campus interview practice", page_icon=":material/work:", layout="wide")
initialize_state()
st.html(
    """
    <style>
    .st-key-coding-editor-panel textarea {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 0.92rem;
        line-height: 1.5;
    }

    .st-key-session-status-pills [data-testid="stHorizontalBlock"],
    .st-key-session-action-buttons [data-testid="stHorizontalBlock"],
    .st-key-sql-action-buttons [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap;
    }

    @media (max-width: 640px) {
        .st-key-coding-editor-panel textarea {
            font-size: 0.86rem;
        }
    }
    </style>
    """
)
st.title("Campus interview practice", icon=":material/forum:")
st.caption("Practice technical, behavioral, and coding interviews.")
api_key = get_api_key()

with st.sidebar:
    st.title("Practice setup")
    with st.container(border=True):
        st.subheader("Practice plan")
        st.caption("Choose your role, interview format, focus, and round length.")
        role = st.selectbox("Target role", ROLES)
        practice_type = st.selectbox("Practice type", PRACTICE_TYPES)
        if practice_type == "Coding practice":
            topic = "Coding practice"
            coding_domain = st.selectbox("Coding domain", CODING_DOMAINS)
            coding_languages = LANGUAGES_BY_DOMAIN[coding_domain]
            coding_language = st.selectbox("Programming language", coding_languages)
        else:
            topic = st.selectbox("Interview focus", TOPICS)
            coding_domain = ""
            coding_language = ""
        subtopic_options = get_subtopic_options(
            practice_type, topic, coding_domain
        )
        subtopic = (
            st.selectbox("Focused sub-topic (optional)", subtopic_options)
            if subtopic_options
            else ""
        )
        difficulty = st.selectbox(
            "Difficulty level",
            DIFFICULTIES,
            help=(
                "Beginner / Fresher uses plain-language questions about one basic concept, "
                "with no advanced algorithms or hidden assumptions."
            ),
        )
        question_limit = st.slider(
            "Questions in this round", min_value=3, max_value=10, value=5
        )

    with st.container(border=True):
        st.subheader("Resume & study options")
        st.caption("Add resume context and tailor the feedback you receive.")
        uploaded_resume = st.file_uploader(
            "Resume (optional PDF)",
            type=["pdf"],
            help="Add a text-based PDF for resume-aware interview questions.",
        )
        if uploaded_resume is not None:
            try:
                reader = PdfReader(BytesIO(uploaded_resume.getvalue()))
                st.session_state.resume_text = "\n".join(
                    page.extract_text() or "" for page in reader.pages
                ).strip()
                if not st.session_state.resume_text:
                    st.warning("No selectable text was found in that PDF.")
            except Exception as error:
                st.session_state.resume_text = ""
                st.warning(f"Could not read the PDF: {error}")
        else:
            st.session_state.resume_text = ""

        resume_focus = "Balanced"
        if st.session_state.resume_text:
            resume_focus = st.selectbox(
                "Resume focus",
                ["Balanced", "Projects only", "Skills only"],
                key="resume_focus",
            )
        learning_mode = st.toggle(
            "Show study notes",
            value=False,
            help="Add concept explanations and learning searches to answer feedback.",
        )
        feedback_style = st.segmented_control(
            "Feedback style",
            ["Guided coaching", "Strict placement"],
            default="Guided coaching",
        )
        if learning_mode:
            st.caption("Explanations and suggested reading appear with your feedback.")

    start_clicked = st.button(
        "Start / reset interview",
        icon=":material/play_arrow:",
        type="primary",
        width="stretch",
    )
    end_clicked = st.button(
        "End and evaluate",
        icon=":material/assignment_turned_in:",
        width="stretch",
        disabled=st.session_state.status != "in_progress",
    )
    with st.container(border=True):
        st.subheader("API account")
        if api_key:
            st.badge("Groq API key detected", icon=":material/check_circle:", color="green")
            st.caption(f"Model: {MODEL_NAME}")
        else:
            st.badge("API key not configured", icon=":material/error:", color="orange")
            st.caption("Add GROQ_API_KEY to .env or Streamlit secrets to start a round.")

active_config = st.session_state.interview_config
if active_config:
    active_role = active_config.get("role", role)
    active_focus = (
        active_config.get("coding_domain", "")
        if active_config.get("practice_type") == "Coding practice"
        else active_config.get("subtopic")
        if active_config.get("subtopic")
        and not active_config.get("subtopic", "").startswith("Any ")
        else active_config.get("topic", topic)
    )
    active_difficulty = active_config.get("difficulty", difficulty)
    active_question_limit = active_config.get("question_limit", question_limit)
else:
    active_role = role
    active_focus = coding_domain if practice_type == "Coding practice" else topic
    active_difficulty = difficulty
    active_question_limit = question_limit
status_badges = {
    "setup": ("Ready to practice", "blue"),
    "in_progress": ("Round in progress", "green"),
    "completed": ("Round complete", "gray"),
}
status_label, status_color = status_badges[st.session_state.status]
with st.container(
    horizontal=True,
    vertical_alignment="center",
    gap="small",
    key="session-status-pills",
):
    st.badge(status_label, color=status_color)
    st.badge(f"Role · {active_role}", color="blue")
    st.badge(f"Focus · {active_focus}", color="violet")
    st.badge(f"Difficulty · {active_difficulty}", color="orange")
    if active_config:
        question_count = min(
            st.session_state.questions_asked, active_question_limit
        )
    else:
        question_count = 0
    st.badge(
        f"Questions · {question_count}/{active_question_limit}",
        color="gray",
    )

if start_clicked:
    if not api_key:
        st.error(
            "The interview service is not configured. Add your provider key to the local "
            ".env file, then restart the app."
        )
    else:
        config = {
            "role": role,
            "practice_type": practice_type,
            "topic": topic,
            "subtopic": subtopic,
            "difficulty": difficulty,
            "question_limit": question_limit,
            "resume_text": st.session_state.resume_text,
            "resume_focus": resume_focus,
            "learning_mode": learning_mode,
            "feedback_style": feedback_style or "Guided coaching",
            "coding_domain": coding_domain,
            "coding_language": coding_language,
        }
        try:
            start_session(config, api_key)
        except Exception as error:
            st.session_state.status = "setup"
            st.error(f"Could not start this session. Check the service settings and try again. Details: {error}")

if end_clicked:
    if api_key:
        finish_interview(api_key)
    else:
        st.error("The interview service is not configured. Check your local .env settings and restart the app.")

if st.session_state.status == "setup":
    st.subheader("Start with a plan")
    st.write(
        "Choose a role, topic, and difficulty in the sidebar. Your interviewer will ask "
        "one question at a time and respond to your answers."
    )
    st.caption("You can add a resume for project-specific questions or turn on study notes for extra explanations.")

    st.subheader("How a session works")
    setup_cols = st.columns(3, gap="medium")
    setup_cards = [
        ("01", "Choose a focus", "Pick a role and the round you want to practice."),
        ("02", "Work through questions", "Answer at your own pace; skip or ask for a hint when needed."),
        ("03", "Review your answers", "Get feedback and save a summary when you finish."),
    ]
    for column, (number, heading, description) in zip(setup_cols, setup_cards):
        with column:
            with st.container(border=True):
                st.caption(number)
                st.markdown(f"**{heading}**")
                st.write(description)
else:
    config = st.session_state.interview_config
    question_limit = config.get("question_limit", 5)
    progress = min(st.session_state.questions_asked / question_limit, 1.0)
    session_col, progress_col = st.columns([1, 2], vertical_alignment="center")
    with session_col:
        st.markdown(f"**{config.get('role')}**")
        st.caption(f"{config.get('topic')} · {config.get('difficulty')}")
        if config.get("subtopic") and not config["subtopic"].startswith("Any "):
            st.caption(f"Focus: {config['subtopic']}")
        status_text = "In progress" if st.session_state.status == "in_progress" else "Complete"
        st.caption(f"Session status: {status_text}")
    with progress_col:
        st.progress(
            progress,
            text=f"Round progress · question {min(st.session_state.questions_asked, question_limit)} of {question_limit}",
        )
    if st.session_state.status == "in_progress":
        render_question_timer()
    st.divider()
    coding_challenge_number = 0
    for message_index, message in enumerate(st.session_state.messages):
        avatar = ":material/record_voice_over:" if message["role"] == "assistant" else ":material/person:"
        with st.chat_message(message["role"], avatar=avatar):
            challenge = message.get("challenge")
            if challenge and message["role"] == "assistant":
                coding_challenge_number += 1
                st.badge(
                    f"Challenge {coding_challenge_number}",
                    icon=":material/code:",
                    color="violet",
                )
                with st.container(border=True):
                    st.markdown(f"### {challenge['title']}")
                    st.caption(
                        f"{challenge['domain']} · {challenge['language']}"
                    )
                    st.markdown(challenge["prompt"])
                    with st.expander("Sample schema and test cases"):
                        if challenge.get("setup_sql"):
                            st.caption("Sample SQLite tables and rows")
                            st.code(challenge["setup_sql"], language="sql")
                        for case_input, expected in challenge["tests"]:
                            st.markdown(
                                f"- Input: `{case_input}` → Expected: `{expected}`"
                            )
                if challenge.get("domain") != "SQL & Databases":
                    st.caption("Submitted code is reviewed by the AI and is not executed.")
            elif challenge and message["role"] == "user":
                st.badge("Your submission", icon=":material/terminal:", color="blue")
                st.code(
                    message["content"],
                    language=challenge["language"].lower(),
                )
            elif message["role"] == "assistant":
                if message["content"].startswith("Hint:"):
                    st.badge("Hint", icon=":material/lightbulb:", color="orange")
                elif message.get("is_follow_up"):
                    st.badge(
                        "Follow-up",
                        icon=":material/reply:",
                        color="violet",
                    )
                else:
                    st.badge("Interviewer", icon=":material/person_pin:")
                st.markdown(message["content"])
            else:
                st.badge("Your answer", icon=":material/person:", color="blue")
                st.markdown(message["content"])
            if feedback := message.get("feedback"):
                with st.expander("Answer feedback", icon=":material/insights:"):
                    with st.container(border=True):
                        st.markdown("**Confidence check**")
                        st.caption("Rate your confidence before reviewing the example.")
                        confidence = st.feedback(
                            "stars", key=f"confidence_{message_index}"
                        )
                        if confidence is not None:
                            st.caption(f"Self-rating: {confidence + 1}/5")
                    st.markdown("**What went well**")
                    st.write(feedback["good"])
                    st.markdown("**What to improve**")
                    st.write(feedback["missing"])
                    st.markdown("**Stronger example**")
                    st.write(feedback["sample_answer"])
                    if feedback.get("explanation"):
                        st.divider()
                        st.markdown("**Study notes**")
                        st.write(feedback["explanation"])
                        concepts = feedback.get("key_concepts", [])
                        if concepts:
                            st.caption("Key concepts")
                            st.markdown("\n".join(f"- {concept}" for concept in concepts))
                        resources = feedback.get("resources", [])
                        if resources:
                            st.caption("Search these topics")
                            with st.container(horizontal=True, gap="small"):
                                for resource_index, resource in enumerate(resources):
                                    resource_query = quote_plus(resource)
                                    st.link_button(
                                        resource,
                                        f"https://www.google.com/search?q={resource_query}",
                                        icon=":material/open_in_new:",
                                        key=f"learning_resource_{message_index}_{resource_index}",
                                    )

    if st.session_state.interviewer_error:
        st.error(f"The interviewer could not respond. Details: {st.session_state.interviewer_error}")
        if st.button("Retry interviewer response") and api_key and st.session_state.messages:
            last_message = st.session_state.messages[-1]
            if last_message["role"] == "user":
                respond_to_latest_answer(api_key)
                st.rerun()
    if st.session_state.last_action_error:
        st.error(f"Could not update the question: {st.session_state.last_action_error}")

    if st.session_state.status == "in_progress":
        with st.container(border=True):
            st.caption("Need a nudge? Ask for a hint, try another prompt, or skip ahead.")
            with st.container(
                horizontal=True,
                vertical_alignment="center",
                gap="small",
                key="session-action-buttons",
            ):
                if st.button(
                    "Skip question",
                    icon=":material/skip_next:",
                    width="stretch",
                ):
                    request_question_action(api_key, "skip")
                    st.rerun()
                if st.button(
                    "Try another",
                    icon=":material/refresh:",
                    width="stretch",
                ):
                    request_question_action(api_key, "retry")
                    st.rerun()
                if st.button(
                    "Give me a hint",
                    icon=":material/lightbulb:",
                    width="stretch",
                ):
                    request_question_action(api_key, "hint")
                    st.rerun()

        if config.get("topic") == "Coding practice":
            challenge = current_coding_challenge()
            if challenge:
                language = config.get("coding_language", "Python")
                editor_key = f"coding_solution_{st.session_state.questions_asked}_{len(st.session_state.coding_challenges)}"
                with st.container(border=True, key="coding-editor-panel"):
                    st.markdown("**Write your solution**")
                    st.caption(
                        f"Challenge {st.session_state.questions_asked} · "
                        f"{challenge['domain']} · {language}"
                    )
                    submitted_code = st.text_area(
                        f"{language} solution",
                        value=challenge["starter_code"],
                        key=editor_key,
                        height=260,
                        help=(
                            "Run queries only against the isolated in-memory sample database."
                            if config.get("coding_domain") == "SQL & Databases"
                            else f"Write your {language} solution; the app reviews but does not execute it."
                        ),
                    )
                    run_sql_clicked = False
                    with st.container(
                        horizontal=True,
                        vertical_alignment="center",
                        gap="small",
                        key="sql-action-buttons",
                    ):
                        if config.get("coding_domain") == "SQL & Databases":
                            run_sql_clicked = st.button(
                                "Run SQL on sample table",
                                icon=":material/database:",
                                width="stretch",
                            )
                        submit_clicked = st.button(
                            "Submit solution",
                            icon=":material/send:",
                            type="primary",
                            width="stretch",
                        )
                    if run_sql_clicked:
                        try:
                            st.session_state.sql_run_result = run_sql_sample(
                                challenge["setup_sql"], submitted_code
                            )
                            st.session_state.sql_run_error = ""
                        except (sqlite3.Error, ValueError) as error:
                            st.session_state.sql_run_result = None
                            st.session_state.sql_run_error = str(error)
                    if config.get("coding_domain") == "SQL & Databases":
                        if st.session_state.sql_run_error:
                            st.error(
                                f"Could not run the sample query: {st.session_state.sql_run_error}"
                            )
                        if st.session_state.sql_run_result is not None:
                            sql_result = st.session_state.sql_run_result
                            st.dataframe(
                                pd.DataFrame(
                                    sql_result["rows"],
                                    columns=sql_result["columns"],
                                ),
                                hide_index=True,
                                alt="Rows returned by the SQL query on the in-memory sample database",
                            )
                            if sql_result["truncated"]:
                                st.caption("Showing the first 500 rows.")
                            st.caption(
                                "Only read-only SQL ran in a temporary in-memory database."
                            )
                    else:
                        st.caption("Submitted code is reviewed by the AI and is not executed.")
                    if submit_clicked:
                        if api_key:
                            handle_candidate_answer(api_key, submitted_code)
                            st.rerun()
        else:
            answer = st.chat_input("Type your answer…")
            if answer:
                if api_key:
                    handle_candidate_answer(api_key, answer.strip())
                    st.rerun()
                else:
                    st.error("The interview service is not configured. Check your local .env settings and restart the app.")

    if st.session_state.status == "completed":
        st.subheader("Round summary", icon=":material/assessment:")
        report = st.session_state.evaluation
        if report:
            score_cols = st.columns(3, gap="medium")
            score_cols[0].metric(
                "Overall score",
                f"{report['overall_score']}/10",
                border=True,
                height="stretch",
            )
            score_cols[1].metric(
                "Communication",
                f"{report['communication_score']}/10",
                border=True,
                height="stretch",
            )
            score_cols[2].metric(
                "Technical depth",
                f"{report['technical_depth_score']}/10",
                border=True,
                height="stretch",
            )

            st.subheader("Feedback highlights", icon=":material/rate_review:")
            sections = st.columns(2, gap="medium")
            with sections[0]:
                with st.container(border=True):
                    st.markdown("#### Strengths")
                    for item in report["strengths"]:
                        st.markdown(f"- {item}")
            with sections[1]:
                with st.container(border=True):
                    st.markdown("#### Areas to improve")
                    for item in report["areas_to_improve"]:
                        st.markdown(f"- {item}")
            st.subheader("A stronger response", icon=":material/auto_awesome:")
            with st.container(border=True):
                st.write(report["sample_better_answer"])
        elif st.session_state.evaluation_error:
            st.error(f"Evaluation could not be generated: {st.session_state.evaluation_error}")
            if st.button("Retry evaluation") and api_key:
                finish_interview(api_key)
                st.rerun()

        st.subheader("Export your round", icon=":material/download:")
        export_cols = st.columns(2, gap="medium")
        with export_cols[0]:
            st.download_button(
                "Download full report (.pdf)",
                data=build_download_pdf(),
                file_name="interview_report.pdf",
                mime="application/pdf",
                icon=":material/picture_as_pdf:",
                width="stretch",
            )
        with export_cols[1]:
            st.download_button(
                "Download transcript (.md)",
                data=build_download_text(),
                file_name="interview_transcript_and_feedback.md",
                mime="text/markdown",
                icon=":material/description:",
                width="stretch",
            )
        with st.container(border=True):
            st.subheader("Shareable summary", icon=":material/share:")
            st.caption("Copy this summary or download it as Markdown.")
            summary = build_share_summary()
            st.code(summary, language="markdown")
            st.download_button(
                "Download summary to share",
                data=summary,
                file_name="interview_summary.md",
                mime="text/markdown",
                icon=":material/share:",
                width="stretch",
            )

st.subheader("Progress & history", icon=":material/insights:")
try:
    history = load_history()
except (OSError, json.JSONDecodeError, ValueError) as error:
    history = []
    st.error(f"Could not read local session history: {error}")

history = [entry for entry in history if isinstance(entry, dict)]
progress_tab, history_tab = st.tabs(["Progress", "Round history"])
if history:
    history_frame = pd.DataFrame(history)
    if "focus_area" not in history_frame:
        history_frame["focus_area"] = ""
    for column, default_value in (
        ("role", ""),
        ("completed_at", ""),
        ("overall_score", 0),
        ("communication_score", 0),
        ("technical_depth_score", 0),
        ("questions_answered", 0),
    ):
        if column not in history_frame:
            history_frame[column] = default_value
    history_frame["completed_at"] = pd.to_datetime(
        history_frame["completed_at"], errors="coerce", utc=True
    )
    for score_column in (
        "overall_score",
        "communication_score",
        "technical_depth_score",
    ):
        history_frame[score_column] = pd.to_numeric(
            history_frame[score_column], errors="coerce"
        )
    history_frame["focus_area"] = history_frame["focus_area"].fillna("General")
    with progress_tab:
        render_progress_overview(
            history,
            history_frame,
            api_key,
            learning_mode,
            feedback_style,
        )
    with history_tab:
        st.markdown("Review completed rounds and scores.")
        render_history_table(history_frame)
else:
    with progress_tab:
        st.info("Completed rounds with evaluation scores will appear here.")
    with history_tab:
        st.info("Your completed rounds will appear here.")

if st.session_state.history_error:
    st.error(f"Could not save this session to local history: {st.session_state.history_error}")