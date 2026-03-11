from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from dental_agent.tools.csv_writer import book_appointment
from dental_agent.tools.csv_reader import get_available_slots
from dental_agent.config.settings import MODEL_NAME, TEMPERATURE

def get_booking_agent():
    llm = ChatOpenAI(model=MODEL_NAME, temperature=TEMPERATURE)
    tools = [get_available_slots, book_appointment]
    system_message = "You are a helpful dental booking agent. Help users book an appointment. Ask for any missing details (patient ID, doctor name, date/time slot, specialization) step by step if they are not provided, then use your tool to book it."
    return create_react_agent(llm, tools=tools, prompt=system_message)
