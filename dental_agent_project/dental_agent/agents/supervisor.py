from typing import Literal
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from dental_agent.config.settings import MODEL_NAME, TEMPERATURE

class RouterSchema(BaseModel):
    intent: Literal["get_info", "book", "cancel", "reschedule", "end"] = Field(
        description="The intent of the user request"
    )
    next_agent: Literal["info_agent", "booking_agent", "cancellation_agent", "rescheduling_agent", "end"] = Field(
        description="The agent to route the request to"
    )
    reasoning: str = Field(description="Explanation of the decision")

def get_supervisor_agent():
    llm = ChatOpenAI(model=MODEL_NAME, temperature=TEMPERATURE)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a supervisor routing requests to specialized agents for a Dental Appointment Management System. "
                   "Analyze the user request and determine the intent based on the conversation history. "
                   "You must route to one of the following: 'info_agent' (checking availability, lookup up appointments), "
                   "'booking_agent' (booking new appointments), 'cancellation_agent' (cancelling existing appointments), "
                   "'rescheduling_agent' (moving an appointment to a new time), or 'end' (if user says goodbye or thanks)."),
        MessagesPlaceholder(variable_name="messages"),
    ])
    
    return prompt | llm.with_structured_output(RouterSchema)
