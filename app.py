import streamlit as st
import os, re
import pandas as pd
import matplotlib.pyplot as plt
from sqlalchemy import create_engine, text
import google.generativeai as genai

# --- Konfigurasi LLM (dari Colab Secrets) ---
# Streamlit Secrets should be configured with GOOGLE_API_KEY
# Example: https://docs.streamlit.io/deploy/streamlit-cloud/connect-to-data-sources/secrets
try:
    api_key = st.secrets["GOOGLE_API_KEY"]
    MODEL_NAME = "gemini-2.5-flash" # Using the model identified as available
    genai.configure(api_key=api_key)
    llm_model = genai.GenerativeModel(MODEL_NAME)
    LLM_CONFIGURED = True
except KeyError:
    st.error("API Key not found in Streamlit Secrets. Please add 'GOOGLE_API_KEY' to your secrets.toml file.")
    LLM_CONFIGURED = False
except Exception as e:
    st.error(f"Failed to configure LLM: {e}")
    LLM_CONFIGURED = False

# --- Skema Database ---
SCHEMA_STR = """assets(asset_id, nama, jenis, lokasi)
outages(outage_id, asset_id, mulai, selesai, durasi_menit, penyebab)

Relasi:
- outages.asset_id -> assets.asset_id
Catatan: 'mulai' & 'selesai' berformat 'YYYY-MM-DD HH:MM'.
         durasi_menit = lama gangguan dalam menit."""

# --- Database PostgreSQL (assumes local PG is running or accessible) ---
try:
    engine = create_engine("postgresql+psycopg2://postgres:postgres@localhost:5432/miniproject")
    with engine.connect() as conn:
        conn.execute(text("SELECT 1")) # Test connection
    DB_CONNECTED = True
except Exception as e:
    st.error(f"Failed to connect to PostgreSQL: {e}. Please ensure PostgreSQL is running and configured correctly. (e.g., `!service postgresql start` and database loaded)")
    DB_CONNECTED = False


# --- Fungsi Pipeline ---

FORBIDDEN = ["drop", "delete", "update", "insert", "alter", "truncate", "create", "grant"]

def build_prompt(question: str) -> str:
    prompt = f"""
Anda adalah penerjemah bahasa natural ke SQL PostgreSQL. Anda akan diberikan skema database dan sebuah pertanyaan.
Tugas Anda adalah menghasilkan satu query PostgreSQL SELECT yang akurat berdasarkan pertanyaan, dan TIDAK ADA TEKS LAINNYA. Jangan berikan penjelasan atau markdown formatting.

Skema database:
{SCHEMA_STR}

Pertanyaan: {question}
SQL:"""
    return prompt

def generate_sql(question: str) -> str:
    if not LLM_CONFIGURED:
        return ""
    resp = llm_model.generate_content(build_prompt(question))
    sql = resp.text
    sql = re.sub(r'```sql\n|```', '', sql).strip()
    return sql

def validate_sql(sql: str) -> bool:
    sql_lower = sql.strip().lower()
    if not sql_lower:
        return False
    if not sql_lower.startswith("select"):
        return False
    for keyword in FORBIDDEN:
        if keyword in sql_lower:
            return False
    if ";" in sql_lower[:-1]:
        return False
    return True

def run_sql(sql: str) -> pd.DataFrame:
    if not DB_CONNECTED:
        raise Exception("Database not connected.")
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn)

def visualize(df: pd.DataFrame) -> list:
    output_components = []
    if df.empty:
        output_components.append({"type": "text", "content": "Tidak ada data untuk divisualisasikan."})
        return output_components

    num_cols = len(df.columns)

    if num_cols == 2:
        col1, col2 = df.columns[0], df.columns[1]
        df_copy = df.copy()

        is_col1_datetime = False
        try:
            df_copy[col1] = pd.to_datetime(df_copy[col1], errors='coerce')
            if not df_copy[col1].isnull().all():
                is_col1_datetime = True
        except:
            pass

        is_col2_datetime = False
        try:
            df_copy[col2] = pd.to_datetime(df_copy[col2], errors='coerce')
            if not df_copy[col2].isnull().all():
                is_col2_datetime = True
        except:
            pass

        is_col1_numeric = pd.api.types.is_numeric_dtype(df_copy[col1])
        is_col2_numeric = pd.api.types.is_numeric_dtype(df_copy[col2])

        # Line Chart (Datetime vs Numeric)
        if is_col1_datetime and is_col2_numeric:
            df_copy.sort_values(by=col1, inplace=True)
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(df_copy[col1], df_copy[col2], marker='o', linestyle='-')
            ax.set_xlabel(col1.replace('_', ' ').title())
            ax.set_ylabel(col2.replace('_', ' ').title())
            ax.set_title(f'{col2.replace("_", " ").title()} per {col1.replace("_", " ").title()}')
            plt.xticks(rotation=45, ha='right')
            ax.grid(True, linestyle='--', alpha=0.7)
            output_components.append({"type": "pyplot", "content": fig})
            plt.close(fig)
            return output_components
        elif is_col2_datetime and is_col1_numeric:
            df_copy.sort_values(by=col2, inplace=True)
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(df_copy[col2], df_copy[col1], marker='o', linestyle='-')
            ax.set_xlabel(col2.replace('_', ' ').title())
            ax.set_ylabel(col1.replace('_', ' ').title())
            ax.set_title(f'{col1.replace("_", " ").title()} per {col2.replace("_", " ").title()}')
            plt.xticks(rotation=45, ha='right')
            ax.grid(True, linestyle='--', alpha=0.7)
            output_components.append({"type": "pyplot", "content": fig})
            plt.close(fig)
            return output_components

        # Bar Chart (Categorical vs Numeric)
        categorical_col = None
        value_col = None

        if is_col1_numeric and (pd.api.types.is_string_dtype(df_copy[col2]) or pd.api.types.is_object_dtype(df_copy[col2]) or pd.api.types.is_categorical_dtype(df_copy[col2])):
            value_col = col1
            categorical_col = col2
        elif is_col2_numeric and (pd.api.types.is_string_dtype(df_copy[col1]) or pd.api.types.is_object_dtype(df_copy[col1]) or pd.api.types.is_categorical_dtype(df_copy[col1])):
            value_col = col2
            categorical_col = col1

        if categorical_col and value_col:
            df_sorted = df_copy.sort_values(by=value_col, ascending=False)
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.bar(df_sorted[categorical_col], df_sorted[value_col], color='skyblue')
            ax.set_xlabel(categorical_col.replace('_', ' ').title())
            ax.set_ylabel(value_col.replace('_', ' ').title())
            ax.set_title(f'{value_col.replace("_", " ").title()} per {categorical_col.replace("_", " ").title()}')
            plt.xticks(rotation=45, ha='right')
            ax.grid(axis='y', linestyle='--', alpha=0.7)
            plt.tight_layout()
            output_components.append({"type": "pyplot", "content": fig})
            plt.close(fig)
            return output_components

    # Fallback: display table if no suitable plot found or if column count is not 2
    output_components.append({"type": "text", "content": "Tidak dapat membuat grafik yang relevan. Menampilkan tabel hasil:"})
    output_components.append({"type": "dataframe", "content": df})
    return output_components

def ask(question: str) -> list:
    output_components = []
    output_components.append({"type": "text", "content": f"**Pertanyaan:** {question}"})
    output_components.append({"type": "text", "content": "Mencoba menghasilkan SQL..."})

    sql = generate_sql(question)
    if not sql and not LLM_CONFIGURED: # If generate_sql failed due to LLM config
        output_components.append({"type": "error", "content": "LLM not configured. Please check API key."})
        return output_components

    # Retry mechanism for SQL generation if validation fails
    validation_attempts = 0
    while not validate_sql(sql) and validation_attempts < 1:
        output_components.append({"type": "text", "content": "SQL tidak valid, mencoba menghasilkan ulang..."})
        sql = generate_sql(question)
        validation_attempts += 1

    if not validate_sql(sql):
        output_components.append({"type": "error", "content": "SQL yang dihasilkan tidak valid setelah beberapa percobaan. Tidak dapat melanjutkan."})
        output_components.append({"type": "code", "content": sql, "language": "sql"})
        return output_components

    output_components.append({"type": "code", "content": f"SQL yang dihasilkan:\n{sql}", "language": "sql"})

    if DB_CONNECTED:
        try:
            output_components.append({"type": "text", "content": "Menjalankan SQL..."})
            df = run_sql(sql)
            if df.empty:
                output_components.append({"type": "text", "content": "Query berhasil dijalankan, tetapi mengembalikan hasil kosong."})
                output_components.append({"type": "dataframe", "content": df})
            else:
                output_components.append({"type": "text", "content": "Hasil query:"})
                output_components.extend(visualize(df))
        except Exception as e:
            output_components.append({"type": "error", "content": f"Gagal menjalankan query SQL: {e}"})
            output_components.append({"type": "text", "content": "Mohon periksa query atau coba pertanyaan lain."})
            output_components.append({"type": "code", "content": sql, "language": "sql"})
    else:
        output_components.append({"type": "warning", "content": "Database tidak terhubung. Tidak dapat menjalankan query."})
    return output_components

# --- Streamlit UI ---
st.set_page_config(page_title="Conversational Analytics", layout="wide")
st.title("Mini Project — Conversational Analytics (Text-to-SQL)")
st.caption("Use Case C: Aset & Gangguan")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["type"] == "text":
            st.markdown(message["content"])
        elif message["type"] == "code":
            st.code(message["content"], language=message["language"])
        elif message["type"] == "dataframe":
            st.dataframe(message["content"])
        elif message["type"] == "pyplot":
            st.pyplot(message["content"])
        elif message["type"] == "error":
            st.error(message["content"])
        elif message["type"] == "warning":
            st.warning(message["content"])

if prompt := st.chat_input("Ada pertanyaan lain?"):
    st.session_state.messages.append({"role": "user", "type": "text", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        response_components = ask(prompt)
        for comp in response_components:
            if comp["type"] == "text":
                st.markdown(comp["content"])
            elif comp["type"] == "code":
                st.code(comp["content"], language=comp.get("language", "text"))
            elif comp["type"] == "dataframe":
                st.dataframe(comp["content"])
            elif comp["type"] == "pyplot":
                st.pyplot(comp["content"])
            elif comp["type"] == "error":
                st.error(comp["content"])
            elif comp["type"] == "warning":
                st.warning(comp["content"])
            st.session_state.messages.append({"role": "assistant", **comp})
