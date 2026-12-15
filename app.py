import streamlit as st
import numpy as np 
import tensorflow as tf
from sklearn.preprocessing import StandardScaler,LabelEncoder,OneHotEncoder
import pandas as pd
import pickle 

# load trained ann model 
model= tf.keras.models.load_model('model.h5')

# load encoder , scaler
with open('label_encoder_gender.pkl','rb') as file:
    label_encoder_gender=pickle.load(file)

with open('ohe_geo.pkl','rb') as file:
    ohe_geo=pickle.load(file)
    
with open('StandardScaler.pkl','rb') as file:
    Scaler=pickle.load(file)

# streamlit app
st.title('Customer Churn Prediction')

# Input
geo = st.selectbox('Geography', ohe_geo.categories_[0])
gender = st.selectbox('Gender', label_encoder_gender.classes_)

age = st.slider('Age', 18, 92, 25)
balance = st.number_input('Balance')
credit_score = st.number_input('Credit score')
estimated_salary = st.number_input('Estimated Salary')

tenure = st.slider('Tenure', 0, 10, 5)
num_of_product = st.slider('Number of products', 1, 4, 1)

has_cr_card = st.selectbox('Has Credit Card', [0, 1])
is_active_member = st.selectbox('Is Active Member', [0, 1])

# prepare input data
input_data=pd.DataFrame(
    {
        'CreditScore':[credit_score],
        'Gender':[label_encoder_gender.transform([gender])[0]],
        'Age':[age],
        'Tenure':[tenure],
        'Balance':[balance],
        'NumOfProducts':[num_of_product],
        'HasCrCard':[has_cr_card],
        'IsActiveMember':[is_active_member],
        'EstimatedSalary':[estimated_salary]
    }
)

#  OHE 'Geography'
input_geo=ohe_geo.transform([[geo]]).toarray()
input_geo_df=pd.DataFrame(input_geo,columns=ohe_geo.get_feature_names_out(['Geography']))

# combine ohe with input data
input_data=pd.concat([input_data.reset_index(drop=True),input_geo_df],axis=1)

# scaled
input_data_scaled=Scaler.transform(input_data)

# predict churn
pred=model.predict(input_data_scaled)
pred_proba=pred[0][0]

st.write(f"Churn probability {pred_proba:.2f}")
if pred_proba>0.5:
    st.write('The customer is likely churn.')
else:
    st.write('The customer is not likely churn.')