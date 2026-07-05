import gradio as gr
import joblib
import numpy as np

model = joblib.load("loan_model.pkl")
scaler = joblib.load("scaler.pkl")

def predict(income, loan, credit, age, emi):

    data = np.array([[income, loan, credit, age, emi]])

    data = scaler.transform(data)

    prediction = model.predict(data)[0]

    if prediction == 1:
        return "✅ Loan Approved"

    return "❌ Loan Rejected"


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="Monthly Income"),
        gr.Number(label="Loan Amount"),
        gr.Radio([0,1],label="Credit History"),
        gr.Number(label="Age"),
        gr.Number(label="Monthly EMI")
    ],
    outputs=gr.Textbox(label="Prediction"),
    title="Loan Prediction System",
    description="Predict whether a loan will be Approved or Rejected."
)

demo.launch()