import streamlit as st
import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler , LabelEncoder , OneHotEncoder
import tensorflow as tf

model = tf.keras.models.load_model('model.keras', compile=False)

with open('label_encoder_gender.pkl','rb') as file:
    label_encoder_gender = pickle.load(file)

with open('onehot_encoder_geo.pkl','rb') as file:
    onehot_encoder_geo = pickle.load(file)

with open('scale.pkl','rb') as file:
    scaler = pickle.load(file)


## Streamlit app


st.title("Customer Churn Prediction")


geogrpahy = st.selectbox('Geography',onehot_encoder_geo.categories_[0])
gender = st.selectbox('Gender',label_encoder_gender.classes_)
age = st.slider('Age',18,92)
balance = st.number_input('Balance')
credit_score = st.number_input('Credit_Score')
estimated_salary = st.number_input('Estimated Salary')
tenure = st.slider('Tenure',0,10)
num_of_products = st.slider("Number of Products",1,4)
has_cr_card = st.selectbox('Has Credit Card',[0,1])
is_active_member = st.selectbox('Is Active Member',[0,1])

# Prepare the input data

input_data = pd.DataFrame({
    'CreditScore' : [credit_score],
    'Gender' : [label_encoder_gender.transform([gender])[0]],
    'Age' : [age],
    'Tenure' : [tenure],
    'Balance' : [balance],
    'NumOfProducts' :[num_of_products],
    'HasCrCard' : [has_cr_card],
    'IsActiveMember' : [is_active_member],
    'EstimatedSalary' : [estimated_salary]

})


#One hot Encode 'Geography'
geo_encoded = onehot_encoder_geo.transform([[geogrpahy]]).toarray()
geo_encoded_df = pd.DataFrame(geo_encoded,columns = onehot_encoder_geo.get_feature_names_out(['Geography']))


#Combine one hto encoded columns with input data
input_data = pd.concat([input_data.reset_index(drop=True) , geo_encoded_df],axis = 1)


#Scale the input data

input_data_scaled = scaler.transform(input_data)

# prdict churn 

prediction = model.predict(input_data_scaled)

prediction_proba = prediction[0][0]

if prediction_proba > 0.5:
    st.write(f"The customer is likely to Churn. With Probability {prediction_proba}")
else:
    st.write(f"The customer is not likely to Churn.With Probability {1-prediction_proba}")