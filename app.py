import streamlit as st
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
import numpy as np

# -----------------------------
# Load & Train Model
# -----------------------------
iris = load_iris()
X, y = iris.data, iris.target

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeClassifier(
    criterion='gini',
    max_depth=3,
    random_state=42
)
model.fit(x_train, y_train)

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🌸 Iris Flower Prediction App")
st.write("Enter flower measurements and get prediction instantly!")

st.sidebar.header("Input Features")

# User Inputs
a = st.sidebar.number_input("Sepal Length (cm)", min_value=0.0, max_value=10.0, step=0.1)
b = st.sidebar.number_input("Sepal Width (cm)", min_value=0.0, max_value=10.0, step=0.1)
c = st.sidebar.number_input("Petal Length (cm)", min_value=0.0, max_value=10.0, step=0.1)
d = st.sidebar.number_input("Petal Width (cm)", min_value=0.0, max_value=10.0, step=0.1)

arr = np.array([[a, b, c, d]])

# Define image URLs for each species
image_urls = {
    0: "images_setosa.jpg",      # Iris Setosa
    1: "images_versicolor.jpg", # Iris Versicolor
    2: "images_virginica.jpg"     # Iris Virginica
}

if st.button("Predict Flower Type"):
    y_pred = model.predict(arr)[0]
    if y_pred == 0:
        flower = "🌼 Iris Setosa"
    elif y_pred == 1:
        flower = "🌸 Iris Versicolor"
    else:
        flower = "🌺 Iris Virginica"

    st.success(f"Predicted Flower: **{flower}**")
    # Display the image
    img_url = image_urls.get(y_pred, None)
    if img_url:
        st.image(img_url, caption=flower, use_column_width=True)

# Show Dataset Preview
# if st.checkbox("Show Iris Dataset Sample"):
#     st.write(iris.data[:10])
