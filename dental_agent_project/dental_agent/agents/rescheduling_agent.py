from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from dental_agent.tools.csv_writer import reschedule_appointment
from dental_agent.tools.csv_reader import get_patient_appointments, get_available_slots
from dental_agent.config.settings import MODEL_NAME, TEMPERATURE

def get_rescheduling_agent():
    llm = ChatOpenAI(model=MODEL_NAME, temperature=TEMPERATURE)
    tools = [get_patient_appointments, get_available_slots, reschedule_appointment]
    system_message = "You are a helpful dental rescheduling agent. Help users reschedule an appointment. You need patient ID, old date/time slot, new date/time slot, and doctor name. Check availabilities if needed."
    return create_react_agent(llm, tools=tools, prompt=system_message)
