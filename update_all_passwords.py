import sqlite3
from werkzeug.security import generate_password_hash
import os

db_path = os.path.join('instance', 'inventory.db')
new_password = "1274"

if not os.path.exists(db_path):
    print(f"Database not found at {db_path}")
else:
    try:
        new_hash = generate_password_hash(new_password)
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Update all users
        cursor.execute("UPDATE users SET password = ?", (new_hash,))
        conn.commit()
        
        print(f"Successfully updated {cursor.rowcount} user(s) to the new password.")
        conn.close()
    except Exception as e:
        print(f"An error occurred: {e}")
