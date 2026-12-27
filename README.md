# Height Prediction Using Machine Learning

## Project Overview
This project predicts a person's height based on their weight using Machine Learning.

I developed this project using Python and Linear Regression. The application provides a simple user interface using Streamlit.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- SQLite
- Pickle

## Machine Learning Algorithm
**Linear Regression**

## Dataset
The project uses a Height-Weight dataset containing:
- Weight
- Height

## Project Features
- Data loading and preprocessing
- Exploratory Data Analysis (EDA)
- Feature scaling using StandardScaler
- Linear Regression model training
- Height prediction
- Model evaluation
- Prediction history using SQLite
- Interactive Streamlit dashboard

## Model Evaluation
The model is evaluated using:
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

## Project Structure

```text
Height_Prediction_Project/
│
├── app.py
├── database.py
├── train_model.py
├── height-weight.csv
├── model.pkl
├── scaler.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd Height-Prediction-ML
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

```bash
python train_model.py
```

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

## Author
Settipalli Venkata Narasimhulu(AI & Data Science Student)

## Conclusion
This project demonstrates how Machine Learning Linear Regression can be used to predict height based on weight through an interactive web application.
