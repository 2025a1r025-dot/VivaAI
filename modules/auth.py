import hashlib
import hmac
import secrets

from modules.database import get_connection


# ==========================================
# 1. CREATE USERS TABLE
# ==========================================

def initialize_auth_database():

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            name TEXT NOT NULL,

            email TEXT NOT NULL UNIQUE,

            password_hash TEXT NOT NULL,

            salt TEXT NOT NULL,

            created_at TEXT DEFAULT CURRENT_TIMESTAMP

        )
    """)

    connection.commit()
    connection.close()


# ==========================================
# 2. HASH PASSWORD
# ==========================================

def hash_password(password, salt=None):

    if salt is None:
        salt = secrets.token_hex(16)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        310000
    ).hex()

    return password_hash, salt


# ==========================================
# 3. REGISTER USER
# ==========================================

def register_user(name, email, password):

    name = name.strip()
    email = email.strip().lower()

    if not name or not email or not password:
        return False, "All fields are required."

    if len(password) < 8:
        return False, "Password must contain at least 8 characters."

    password_hash, salt = hash_password(password)

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO users (
                name,
                email,
                password_hash,
                salt
            )
            VALUES (?, ?, ?, ?)
        """, (
            name,
            email,
            password_hash,
            salt
        ))

        connection.commit()

        return True, "Registration successful!"

    except Exception as error:

        if "UNIQUE constraint failed" in str(error):
            return False, "An account with this email already exists."

        return False, "Registration failed. Please try again."

    finally:
        connection.close()


# ==========================================
# 4. LOGIN USER
# ==========================================

def login_user(email, password):

    email = email.strip().lower()

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute("""
            SELECT *
            FROM users
            WHERE email = ?
        """, (email,))

        user = cursor.fetchone()

        if user is None:
            return None

        calculated_hash, _ = hash_password(
            password,
            user["salt"]
        )

        if hmac.compare_digest(
            calculated_hash,
            user["password_hash"]
        ):

            return {
                "id": user["id"],
                "name": user["name"],
                "email": user["email"]
            }

        return None

    finally:
        connection.close()