from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from dental_agent.tools.csv_writer import cancel_appointment
from dental_agent.tools.csv_reader import get_patient_appointments
from dental_agent.config.settings import MODEL_NAME, TEMPERATURE

def get_cancellation_agent():
    llm = ChatOpenAI(model=MODEL_NAME, temperature=TEMPERATURE)
    tools = [get_patient_appointments, cancel_appointment]
    system_message = "You are a helpful dental cancellation agent. Help users cancel an appointment by capturing patient ID and the specific time slot. If needed, lookup their appointments first."
    return create_react_agent(llm, tools=tools, prompt=system_message)
