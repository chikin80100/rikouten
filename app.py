import streamlit as st
import keras
from PIL import Image
@st.cache_resource
def load_model():
    return keras.models.load_model('cifar10_cnn.keras')

@st.cache_data
def load_test_data():
    from keras.datasets import cifar10
    (x_train,y_train),(x_test,y_test) = cifar10.load_data()
    return x_test, y_test

model = load_model()
st.write("モデルを読み込みました")
st.write(model.input_shape)

x_test, y_test = load_test_data()

class_names = ["飛行機","自動車","鳥","ネコ","シカ","イヌ","カエル","ウマ","船","トラック"]

i = st.slider("画像の番号",0,9,0)

img = Image.fromarray(x_test[i])
big = img.resize((255,255),Image.NEAREST)
st.image(big)
st.image(x_test[i],width=256)
answer = y_test[i][0]
st.write("正解：",class_names[answer])