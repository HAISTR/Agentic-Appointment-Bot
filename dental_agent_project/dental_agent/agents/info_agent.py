from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from dental_agent.tools.csv_reader import get_available_slots, get_patient_appointments
from dental_agent.config.settings import MODEL_NAME, TEMPERATURE

def get_info_agent():
    llm = ChatOpenAI(model=MODEL_NAME, temperature=TEMPERATURE)
    tools = [get_available_slots, get_patient_appointments]
    system_message = "You are a helpful dental information agent. Use your tools to check available slots and patient appointments depending on user questions. Respond clearly and concisely."
    return create_react_agent(llm, tools=tools, prompt=system_message)
