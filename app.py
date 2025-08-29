import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import warnings
import streamlit as st

warnings.simplefilter("ignore")
a = pd.read_csv("crop_dataset.csv")

a.columns = a.columns.str.strip()

x = a[["N_SOIL","P_SOIL","K_SOIL","TEMPERATURE","HUMIDITY","ph","RAINFALL","STATE","CROP"]]
y = a["CROP_PRICE"]

label = LabelEncoder()
label1 = LabelEncoder()
x["STATE"] = label.fit_transform(x["STATE"].str.lower())
x["CROP"] = label1.fit_transform(x["CROP"].str.lower())

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size = 0.25,random_state = 42)


stand = StandardScaler()
x_train = stand.fit_transform(x_train)
x_test = stand.transform (x_test)



main = LinearRegression()
main.fit(x_train,y_train)

st.title("🧑‍🌾Crop Price Prediction")
with st.form("my_form"):
    n_soil = st.number_input("enter n_soil")
    p_soil = st.number_input("enter p_soil")
    k_soil = st.number_input("enter k_soil")
    temp = st.number_input("enter temperature")
    humi = st.number_input("enter humidity")
    ph = st.number_input("enter ph")
    rain = st.number_input("enter rainfall")
    state = st.text_input("enter state").lower()
    crop = st.text_input("enter crop").lower()
    submit_button = st.form_submit_button("Submit")

if submit_button:
    last = [[n_soil,p_soil,k_soil,temp,humi,ph,rain,label.transform([state])[0],label1.transform([crop])[0]]]
    one_last = stand.transform(last)
    one_last1 = main.predict(one_last)[0]
    lastt = round(one_last1)
    st.write("The price of the crop is ",lastt)







