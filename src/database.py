import sqlite3

DB_NAME = "registros.db"


def init_db():
    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS perguntas (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        usuario TEXT,
        pergunta TEXT,
        resposta TEXT,
        urgencia TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)

    conn.commit()
    conn.close()


def salvar_pergunta(usuario, pergunta, resposta, urgencia):
    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()

    cur.execute("""
    INSERT INTO perguntas (usuario, pergunta, resposta, urgencia)
    VALUES (?, ?, ?, ?)
    """, (usuario, pergunta, resposta, urgencia))

    conn.commit()
    conn.close()