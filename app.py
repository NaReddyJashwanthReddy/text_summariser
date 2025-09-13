import streamlit as st
import torch
from Model.bardsummarizer import BartSummarizer
from Model.tssummarizer import T5Summarizer
from utils.healper import handle_exception
from utils.logger import logger

@st.cache_resource(show_spinner=False)
def model1():
    return BartSummarizer()

@st.cache_resource(show_spinner=False)
def model2():
    return T5Summarizer()

model1=model1()
model2=model2()

@handle_exception
def chat(model,input):
    output=model.summerization(input+"summarize in 100 to 200 words")

    return output

with st.form("chat_form", clear_on_submit=True):
    user_input=st.text_input("Enter the article text below:")
    model_option = st.sidebar.selectbox(
                "Choose summarization model",
                ("Model 1", "Model 2")
            )
    submitted = st.form_submit_button("Summarize")

if submitted and user_input.strip() and model_option:
    if model_option=='Model 1':
        model=model1 
    elif model_option=='Model 2':
        model=model2 
    output=chat(model,user_input.strip())
    st.subheader("Summarize")
    st.write(output)