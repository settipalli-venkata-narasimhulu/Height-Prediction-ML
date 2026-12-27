import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# 1. Read dataset
df = pd.read_csv("height-weight.csv")

# 2. Separate input and output
X = df[['Weight']]
y = df['Height']

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Train model
regression = LinearRegression()
regression.fit(X_train_scaled, y_train)

# 6. Save model
pickle.dump(regression, open('model.pkl', 'wb'))

# 7. Save scaler
pickle.dump(scaler, open('scaler.pkl', 'wb'))

print("Model trained successfully!")
print("Model and scaler saved!")