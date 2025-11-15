
import streamlit as st
from text_to_sql_engine import generate_sql_pipeline, FEW_SHOTS

st.title("🧠 Text-to-SQL Generator (Qwen 1.5B)")

default_schema = """
CREATE TABLE customers(
  id INTEGER,
  name TEXT,
  country TEXT
);

CREATE TABLE orders(
  id INTEGER,
  customer_id INTEGER,
  order_date TEXT,
  total REAL
);
"""

schema = st.text_area("📘 Paste schema", default_schema, height=200)
question = st.text_input("💬 Ask a question", "Top customers by spending")
few = st.text_area("🧩 Few-shot examples (optional)", FEW_SHOTS, height=150)

if st.button("Generate SQL"):
    sql, err, secs = generate_sql_pipeline(question, schema)
    st.write(f"⏱️ {secs:.2f}s")
    if err:
        st.error(err)
    st.code(sql, language="sql")
