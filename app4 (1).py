import streamlit as st
import joblib
import numpy as np

st.title("AIML Model Prediction")

model = st.selectbox(
    "Select Model",
    ["Linear Regression", "Logistic Regression", "KNN", "Naive Bayes"]
)

# ---------------- Linear Regression ----------------

if model == "Linear Regression":

    lr = joblib.load("insurance_model.pkl")

    age = st.number_input("Age")
    sex = st.selectbox("Sex", ["Male","Female"])
    sex_map = {
        "Female": 0,
        "Male": 1,
        
        }
    
    sex = sex_map[sex]
    
    bmi = st.number_input("BMI")
    children = st.number_input("Children")
    smoker = st.selectbox("Smoker", ["Yes","No"])
    smk = {
            "No": 0,
            "Yes": 1,
            
            }
        
    smoker = smk[smoker]
        
    region = st.selectbox(
    "Region",
    ["northeast", "northwest", "southeast", "southwest"] #converting numeric to categorical
    )

    region_map = {
    "northeast": 0,
    "northwest": 1,
    "southeast": 2,
    "southwest": 3
    }

    region = region_map[region]

    data = np.array([[age, sex, bmi, children, smoker, region]])

    if st.button("Predict"):
        data = np.array([[age,sex,bmi,children,smoker,region]])
        pred = lr.predict(data)
        st.success(f"Predicted Expense : {pred[0]:.2f}")

# ---------------- Logistic Regression ----------------

elif model == "Logistic Regression":

    model = joblib.load("logistic_model.pkl")
    scaler = joblib.load("titanic_scaler.pkl")

    pclass = st.number_input("Passenger class")
    sex = st.selectbox("Sex", ["Male","Female"])
    sex_mf = {
            "Female": 0,
            "Male": 1,
            
            }
        
    sex = sex_mf[sex]
    
    age = st.number_input("Age")
    sibsp = st.number_input("Siblings/Spouses")
    parch = st.number_input("Parents/Children")
    fare = st.number_input("Fare")
    embarked = st.selectbox("Embarked", ["Cherbourg","Queenstown","Southampton"])
    embarked_port= {
        "Cherbourg":0,
        "Queenstown":1,
        "Southampton":2,
         }
    embarked=embarked_port[embarked]


    if st.button("Predict"):
        data = np.array([[pclass,sex,age,sibsp,parch,fare,embarked]])
        data = scaler.transform(data)
        pred = model.predict(data)

        if pred[0]==1:
            st.success("Survived")
        else:
            st.error("Not Survived")

# ---------------- KNN ----------------

elif model == "KNN":

    model = joblib.load("knn_model.pkl")
    scaler = joblib.load("titanic_scaler.pkl")

    pclass = st.number_input("Passenger class")
    sex = st.selectbox("Sex", ["Male","Female"])
    sex_mf = {
                "Female": 0,
                "Male": 1,
                
                }
            
    sex = sex_mf[sex]
    
    age = st.number_input("Age")
    sibsp = st.number_input("Siblings/Spouses")
    parch = st.number_input("Parents/Children")
    fare = st.number_input("Fare")
    embarked = st.selectbox("Embarked", ["Cherbourg","Queenstown","Southampton"])
    embarked_port= {
            "Cherbourg":0,
            "Queenstown":1,
            "Southampton":2,
             }
    embarked=embarked_port[embarked]

    if st.button("Predict"):
        data = np.array([[pclass,sex,age,sibsp,parch,fare,embarked]])
        data = scaler.transform(data)
        pred = model.predict(data)

        if pred[0]==1:
            st.success("Survived")
        else:
            st.error("Not Survived")

# ---------------- Naive Bayes ----------------

elif model == "Naive Bayes":

    model = joblib.load("nb_model.pkl")
    scaler = joblib.load("titanic_scaler.pkl")

    pclass = st.number_input("Passenger class")
    sex = st.selectbox("Sex", ["Male","Female"])
    sex_mf = {
                "Female": 0,
                "Male": 1,
                
                }
            
    sex = sex_mf[sex]

    age = st.number_input("Age")
    sibsp = st.number_input("Siblings/Spouses")
    parch = st.number_input("Parents/Children")
    fare = st.number_input("Fare")
    embarked = st.selectbox("Embarked", ["Cherbourg","Queenstown","Southampton"])
    embarked_port= {
            "Cherbourg":0,
            "Queenstown":1,
            "Southampton":2,
             }
    embarked=embarked_port[embarked]

    if st.button("Predict"):
        data = np.array([[pclass,sex,age,sibsp,parch,fare,embarked]])
        data = scaler.transform(data)
        pred = model.predict(data)

        if pred[0]==1:
            st.success("Survived")
        else:
            st.error("Not Survived")