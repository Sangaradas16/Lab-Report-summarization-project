import os 
import re
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from fpdf import FPDF
import nest_asyncio
from llama_index.core import SimpleDirectoryReader, Settings, SummaryIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.tools import QueryEngineTool
from llama_index.core.query_engine.router_query_engine import RouterQueryEngine
from llama_index.core.selectors import LLMSingleSelector
from llama_index.llms.groq import Groq
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False
if "signup_mode" not in st.session_state:
    st.session_state["signup_mode"] = False
if "login_attempts" not in st.session_state:
    st.session_state["login_attempts"] = 0
if "redirect_to_help" not in st.session_state:
    st.session_state["redirect_to_help"] = False
if "users" not in st.session_state:
    st.session_state["users"] = {"admin": "admin123"}

nest_asyncio.apply()

os.environ["GROQ_API_KEY"] = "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"
Settings.llm = Groq(model="llama-3.1-8b-instant")
Settings.embed_model = HuggingFaceEmbedding()

def calculate_risk_ratio(summary_text):
    risk_level = 1
    if "high blood pressure" in summary_text or "hypertension" in summary_text:
        risk_level += 2
    if "diabetes" in summary_text or "high glucose" in summary_text:
        risk_level += 2
    if "severe" in summary_text:
        risk_level += 3
    return f"Level {risk_level} - {'High' if risk_level > 3 else 'Moderate' if risk_level > 2 else 'Low'}"

def login():
    st.title("🔬 Health Insights Login")
    st.markdown("Welcome to our AI-powered platform! Enter your credentials to access personalized health insights.")

    if st.session_state["login_attempts"] >= 3:
        st.error("🚨 Too many failed login attempts! Redirecting to help page...")
        st.session_state["redirect_to_help"] = True
        st.rerun()

    with st.form("login_form"):
        st.subheader("🔐 Login Credentials")

        username = st.text_input("👤 Username")
        password = st.text_input("🔑 Password", type="password")

        submitted = st.form_submit_button("🚀 Login")

        if submitted:
            if username in st.session_state["users"] and st.session_state["users"][username] == password:
                st.session_state["authenticated"] = True
                st.session_state["username"] = username
                st.session_state["login_attempts"] = 0
                st.success(f"✅ Welcome, {username}! Get ready to explore your health insights.")
                st.rerun()
            else:
                st.session_state["login_attempts"] += 1
                st.error(f"⚠ Invalid username or password. ({st.session_state['login_attempts']}/3 attempts)")

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🆕 Sign Up"):
            st.session_state["signup_mode"] = True
            st.rerun()
    with col2:
        st.write("🔐 Don't have an account? Sign up now!")

def signup():
    st.title("🆕 Create an Account")
    with st.form("signup_form"):
        st.subheader("👤 User Details")
        new_username = st.text_input("👤 Choose a Username")
        new_password = st.text_input("🔑 Choose a Password", type="password")
        confirm_password = st.text_input("🔑 Confirm Password", type="password")
        submitted = st.form_submit_button("✅ Sign Up")
        if submitted:
            if new_username in st.session_state["users"]:
                st.error("⚠ Username already exists. Try another.")
            elif new_password != confirm_password:
                st.error("⚠ Passwords do not match.")
            elif not new_username or not new_password:
                st.error("⚠ Please fill in all fields.")
            else:
                st.session_state["users"][new_username] = new_password
                st.success("✅ Account created successfully! Please log in.")
                st.session_state["signup_mode"] = False
                st.rerun()

def dashboard():
    st.title("Clinical Lab Report Analysis & Prediction")
    st.markdown("You are now logged in. Explore your health insights here.")

    uploaded_file = st.file_uploader("📂 Upload your lab report (PDF)", type=["pdf"])

    file_path = None 

    if uploaded_file is not None:
        file_path = f"temp_{uploaded_file.name}"
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success("✅ File uploaded successfully!")

    tabs = st.tabs(["📜 Summarization", "🩺 Prediction", "📊 Dashboard", "❓ Query-based Answering", "💡 Precautions"])

    
    if file_path:
        documents = SimpleDirectoryReader(input_files=[file_path]).load_data()
        splitter = SentenceSplitter(chunk_size=2000, chunk_overlap=20)
        nodes = splitter.get_nodes_from_documents(documents)
        summary_index = SummaryIndex(nodes)
        summary_query_engine = summary_index.as_query_engine(response_mode="tree_summarize", use_async=True)
        summary_tool = QueryEngineTool.from_defaults(query_engine=summary_query_engine, description="Useful for summarization related to the given context")
        query_engine = RouterQueryEngine(selector=LLMSingleSelector.from_defaults(), query_engine_tools=[summary_tool])

        summary_text = ""
        prediction_response = ""
        precaution_advice = ""
        chart_image_path = ""
        risk_ratio = ""

        with tabs[0]:
            st.subheader("📜 Lab Report Summarization")
            if uploaded_file:
                with st.spinner("🔄 Analyzing report..."):
                    prompt = "summarize the given document results with numerical values explanation very briefly without predicting disease."
                    summary_response = query_engine.query(prompt)

                summary_text = summary_response.text if hasattr(summary_response, 'text') else str(summary_response)

                st.subheader("🔍 Summary")
                st.markdown(f"📄 **Summary:**\n\n{summary_text}")
                
                st.download_button(
                    label="📥 Download Summary",
                    data=summary_text,
                    file_name="lab_report_summary.txt",
                    mime="text/plain"
                )
            else:
                st.warning("⚠ Please upload a lab report first.")

        with tabs[1]:
            if uploaded_file:
                with st.spinner("🔄 Processing report..."):
                    prompt = "predict the disease based on the result within 3 words and with patient name"
                    prediction_response = query_engine.query(prompt)

                prediction_text = prediction_response.text if hasattr(prediction_response, 'text') else str(prediction_response)

                risk_ratio = calculate_risk_ratio(summary_text)

                st.subheader("⚕ Predicted Disease")
                st.markdown(f"🩺 **Prediction:** {prediction_text}")
                st.markdown(f"⚠ **Risk Ratio:** {risk_ratio}")

                download_text = f"Prediction: {prediction_text}\nRisk Ratio: {risk_ratio}"
                st.download_button(
                    label="📥 Download Prediction",
                    data=download_text,
                    file_name="lab_report_prediction.txt",
                    mime="text/plain"
                )
            else:
                st.warning("⚠ Please upload a lab report first.")

        with tabs[2]:
            st.subheader("📊 Test Results Visualization")
            if uploaded_file:
                extracted_data = re.findall(r'([\w\s]+):\s*([\d.]+)', summary_text)

                if extracted_data:
                    df = pd.DataFrame(extracted_data, columns=["Test", "Value"])
                    df["Value"] = pd.to_numeric(df["Value"])

                    st.markdown("### 📊 Test Values Comparison")
                    fig, ax = plt.subplots(figsize=(8, 6))
                    sns.barplot(x="Test", y="Value", data=df, palette="coolwarm", ax=ax)
                    ax.set_xlabel("Test Name", fontsize=8)
                    ax.set_ylabel("Measured Value", fontsize=8)
                    ax.set_title("Comparison of Test Results", fontsize=12)
                    plt.xticks(rotation=45, ha="right", fontsize=6)
                    plt.tight_layout()
                    st.pyplot(fig)

                    test_results_text = df.to_string(index=False)
                    
                    st.download_button(
                        label="📥 Download Test Results",
                        data=test_results_text,
                        file_name="test_results.txt",
                        mime="text/plain"
                    )
                else:
                    st.warning("⚠ No numerical data found for visualization.")
            else:
                st.warning("⚠ Please upload a lab report first.")

        with tabs[3]:
            st.subheader("❓ Query-based Information Answering")
            if uploaded_file:
                user_query = st.text_input("Ask a question about the lab report:")

                if user_query:
                    with st.spinner("🔄 Searching for answers..."):
                        prompt = f"Answer the following question based on the lab report: {user_query}"
                        query_response = query_engine.query(prompt)

                    query_text = query_response.text if hasattr(query_response, 'text') else str(query_response)

                    st.subheader("🔍 Answer")
                    st.markdown(f"📝 **Answer:** {query_text}")

                    st.download_button(
                        label="📥 Download Answer",
                        data=query_text,
                        file_name="query_answer.txt",
                        mime="text/plain"
                    )
            else:
                st.warning("⚠ Please upload a lab report first.")

        with tabs[4]:
            st.subheader("💡 Health Precautions and Advice")
            if uploaded_file:
                if prediction_response:
                    if "diabetes" in prediction_text.lower():
                        precaution_advice = (
                            "🔹 **Diabetes Precaution:**\n"
                            "1. Monitor blood sugar levels regularly.\n"
                            "2. Follow a balanced diet with low sugar intake.\n"
                            "3. Exercise regularly to help control blood sugar.\n"
                            "4. Take prescribed medications or insulin as directed.\n"
                            "5. Schedule regular check-ups with your doctor."
                        )
                    elif "hypertension" in prediction_text.lower():
                        precaution_advice = (
                            "🔹 **Hypertension Precaution:**\n"
                            "1. Reduce salt intake and eat a balanced diet.\n"
                            "2. Monitor blood pressure regularly.\n"
                            "3. Avoid excessive alcohol consumption.\n"
                            "4. Manage stress through relaxation techniques.\n"
                            "5. Exercise regularly to maintain a healthy weight."
                        )
                    else:
                        precaution_advice = "🔹 **General Health Advice:**\n"
                        precaution_advice += "1. Stay hydrated.\n"
                        precaution_advice += "2. Eat a nutritious and balanced diet.\n"
                        precaution_advice += "3. Get regular exercise.\n"
                        precaution_advice += "4. Avoid smoking and excessive alcohol intake.\n"
                        precaution_advice += "5. Regularly visit your doctor for check-ups."

                    st.markdown(precaution_advice)

                    st.download_button(
                        label="📥 Download Precautions",
                        data=precaution_advice,
                        file_name="health_precautions.txt",
                        mime="text/plain"
                    )
            else:
                st.warning("⚠ Please upload a lab report first.")

def help_page():
    st.title("❓ Need Help Logging In?")
    st.markdown("It looks like you've had trouble signing in. Here are some options:")
    st.write("🔹 Check your username and password.")
    st.write("🔹 Reset your password if you forgot it.")
    st.write("🔹 Contact support for further assistance.")
    if st.button("🔄 Try Again"):
        st.session_state["login_attempts"] = 0
        st.session_state["redirect_to_help"] = False
        st.rerun()

def main():
    if st.session_state["authenticated"]:
        dashboard()
    elif st.session_state["signup_mode"]:
        signup()
    elif st.session_state["redirect_to_help"]:
        help_page()
    else:
        login()

if __name__ == "__main__":
    main()
