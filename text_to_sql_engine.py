"""
text_to_sql_engine.py
Complete Text-to-SQL pipeline for Streamlit
"""

import re, time, torch, sqlglot
from sqlglot import parse_one
from transformers import AutoTokenizer, AutoModelForCausalLM

# =============================
# Load Model
# =============================

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

print("🔄 Loading model... (1–2 minutes the first time)")

tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    device_map="auto"
)

print("✅ Model loaded successfully!")


# =============================
# Prompt Rules
# =============================

SYSTEM_RULES = (
    "You are a Text-to-SQL generator for SQLite.\n"
    "Return ONLY one SQL SELECT statement. No explanation, no markdown.\n"
    "Rules:\n"
    "- SELECT-only (no INSERT/UPDATE/DELETE/DDL/PRAGMA)\n"
    "- Use only the provided schema\n"
    "- Prefer explicit JOINs\n"
    "- Add LIMIT 50 if results may be large\n"
)

FEW_SHOTS = (
    "-- Example 1\n"
    "-- NL: List 5 recent orders\n"
    "SELECT o.id, c.name\n"
    "FROM orders o\n"
    "JOIN customers c ON o.customer_id = c.id\n"
    "ORDER BY o.order_date DESC\n"
    "LIMIT 5;\n"
)

UNSAFE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|TRIGGER)\b",
    re.IGNORECASE
)


# =============================
# Helper Functions
# =============================

def build_prompt(question, schema_text, few_shots=FEW_SHOTS):
    return (
        f"{SYSTEM_RULES}\n\n"
        f"-- Schema:\n{schema_text}\n\n"
        f"-- Examples:\n{few_shots}\n\n"
        f"-- NL: {question}\n"
        f"-- SQL:"
    )


def clean_one_sql(text):
    """Extract SELECT…; from model output"""
    m = re.search(r"(SELECT[\s\S]*?;)", text, re.IGNORECASE)
    return m.group(1).strip() if m else text.strip()


def is_safe_select(sql):
    if not re.search(r"\bSELECT\b", sql, re.I):
        return False, "Not a SELECT query."
    if UNSAFE.search(sql):
        return False, "Unsafe or forbidden SQL keywords."
    return True, None


def add_limit_if_missing(sql, limit=50):
    if "LIMIT" in sql.upper():
        return sql
    return sql.rstrip(";") + f" LIMIT {limit};"


def try_parse(sql):
    """Check SQL syntax using sqlglot."""
    try:
        parse_one(sql, read="sqlite")
        return True, None
    except Exception as e:
        return False, str(e)


# =============================
# Core LLM Call
# =============================

@torch.no_grad()
def llm_generate_sql(prompt, max_new_tokens=200):
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=0.0,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.eos_token_id
    )
    decoded = tok.decode(out[0], skip_special_tokens=True)
    return clean_one_sql(decoded.split("-- SQL:")[-1])


# =============================
# Repair SQL if incorrect
# =============================

def repair_sql(question, schema_text, prev_sql, error_msg):
    repair_prompt = (
        f"{SYSTEM_RULES}\n\n"
        f"-- Schema:\n{schema_text}\n\n"
        f"-- Previous SQL caused error:\n{error_msg}\n\n"
        f"-- Broken SQL:\n{prev_sql}\n\n"
        f"-- NL: {question}\n"
        f"-- SQL:"
    )
    return llm_generate_sql(repair_prompt, max_new_tokens=150)


# =============================
# FULL PIPELINE
# =============================

def generate_sql_pipeline(question, schema_text, retries=2):
    t0 = time.time()

    # 1) Generate initial SQL
    prompt = build_prompt(question, schema_text)
    sql = llm_generate_sql(prompt)

    # 2) Safety check
    ok, why = is_safe_select(sql)
    if not ok:
        return sql, f"Blocked: {why}", time.time() - t0

    # 3) Add LIMIT
    sql = add_limit_if_missing(sql)

    # 4) Syntax-check
    ok, err = try_parse(sql)
    attempts = 0

    # 5) Repair loop
    while (not ok) and attempts < retries:
        sql = repair_sql(question, schema_text, sql, err)
        ok, err = try_parse(sql)
        attempts += 1

    # 6) Return result
    if not ok:
        return sql, f"Syntax still invalid: {err}", time.time() - t0

    return sql, None, time.time() - t0
