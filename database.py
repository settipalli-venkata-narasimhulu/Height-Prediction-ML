import sqlite3

# Connect to database
connection = sqlite3.connect("predictions.db")

# Create cursor
cursor = connection.cursor()

# Create table
cursor.execute("""
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    weight REAL,
    predicted_height REAL
)
""")

# Save changes
connection.commit()

# Close connection
connection.close()

def save_prediction(weight, predicted_height):

    connection = sqlite3.connect("predictions.db")
    cursor = connection.cursor()

    cursor.execute(
        "INSERT INTO predictions (weight, predicted_height) VALUES (?, ?)",
        (weight, predicted_height)
    )

    connection.commit()
    connection.close()

def get_predictions():
    connection = sqlite3.connect("predictions.db")
    cursor = connection.cursor()

    cursor.execute("SELECT * FROM predictions ORDER BY id DESC")

    records = cursor.fetchall()

    connection.close()

    return records