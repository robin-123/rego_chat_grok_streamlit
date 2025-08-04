import streamlit as st
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage

# --- Configuration ---
load_dotenv() # Load environment variables from .env file

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY not found. Please set it as an environment variable in a .env file.")
    st.stop()

# --- Streamlit App Setup ---
st.set_page_config(page_title="Rego Chatbot (Groq Llama3)", layout="centered")
st.title("Rego Chatbot (Groq Llama3)")

# --- Initialize Session State ---
if "master_csv_content" not in st.session_state:
    st.session_state.master_csv_content = ""
if "format_txt_content" not in st.session_state:
    st.session_state.format_txt_content = ""
if "llm_chain" not in st.session_state:
    st.session_state.llm_chain = None
if "chat_history_messages" not in st.session_state:
    st.session_state.chat_history_messages = []
if "chat_initialized" not in st.session_state:
    st.session_state.chat_initialized = False

# --- File Uploads ---
st.sidebar.header("Upload Files")

uploaded_master_csv = st.sidebar.file_uploader("Upload master.csv", type=["csv"])
if uploaded_master_csv is not None:
    st.session_state.master_csv_content = uploaded_master_csv.read().decode("utf-8")
    st.sidebar.success("master.csv loaded successfully!")

uploaded_format_txt = st.sidebar.file_uploader("Upload format.txt", type=["txt"])
if uploaded_format_txt is not None:
    st.session_state.format_txt_content = uploaded_format_txt.read().decode("utf-8")
    st.sidebar.success("format.txt loaded successfully!")

# --- Chat Initialization Logic ---
def initialize_chat():
    if st.session_state.master_csv_content and st.session_state.format_txt_content and not st.session_state.chat_initialized:
        try:
            llm = ChatGroq(temperature=0, model_name="llama3-70b-8192", groq_api_key=GROQ_API_KEY)

            initial_prompt_text = (
                "You are an expert in generating Rego code based on provided data and a format template.\n"
                "Here is the content of the 'master.csv' file:\n"
                "```csv\n"
                f"{st.session_state.master_csv_content}\n"
                "```\n"
                "Here is the content of the 'format.txt' file, which defines the Rego code structure:\n"
                "```\n"
                f"{st.session_state.format_txt_content}\n"
                "```\n"
                "Your task is to guide the user conversationally to gather necessary parameters (Vendor, MO Type, Checking Attribute, Operation, Value) from the 'master.csv' data, and then generate the Rego code using the 'format.txt' template.\n"
                "If the user provides enough information directly, generate the code. Otherwise, ask clarifying questions, suggest options (like unique MO Types or Checking Attributes if multiple matches are found), and continue the conversation until enough details are collected.\n"
                "Start by asking the user what Rego code they would like to generate."
            )

            # Initialize chat history with the system prompt and initial bot message
            st.session_state.chat_history_messages = [
                HumanMessage(content=initial_prompt_text),
                AIMessage(content="Okay, I can help you generate Rego code. What Rego code would you like to generate?")
            ]

            st.session_state.llm_chain = llm
            st.session_state.chat_initialized = True
            st.success("Chat initialized! You can now start asking questions.")
            st.rerun() # Rerun to display initial bot message
        except Exception as e:
            st.error(f"Failed to initialize chat with LLM: {e}")
            st.session_state.llm_chain = None
            st.session_state.chat_initialized = False

# Call initialization function
initialize_chat()

# --- Chat Display ---
if not st.session_state.chat_initialized:
    st.info("Please upload both 'master.csv' and 'format.txt' to start the chat.")
else:
    for message in st.session_state.chat_history_messages:
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.markdown(message.content)
        elif isinstance(message, AIMessage):
            with st.chat_message("assistant"):
                st.markdown(message.content)

    # --- User Input ---
    if prompt := st.chat_input("Type your message here..."):
        if st.session_state.llm_chain:
            st.session_state.chat_history_messages.append(HumanMessage(content=prompt))
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        response = st.session_state.llm_chain.invoke(st.session_state.chat_history_messages)
                        response_text = response.content
                        st.markdown(response_text)
                        st.session_state.chat_history_messages.append(AIMessage(content=response_text))
                    except Exception as e:
                        st.error(f"Error communicating with LLM: {e}")
                        st.session_state.chat_history_messages.append(AIMessage(content="An error occurred. Please try again."))
        else:
            st.warning("Chat is not initialized. Please upload the required files.")