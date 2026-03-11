from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage
from dental_agent.models.state import ConversationState
from dental_agent.agents.supervisor import get_supervisor_agent
from dental_agent.agents.info_agent import get_info_agent
from dental_agent.agents.booking_agent import get_booking_agent
from dental_agent.agents.cancellation_agent import get_cancellation_agent
from dental_agent.agents.rescheduling_agent import get_rescheduling_agent

def create_workflow():
    workflow = StateGraph(ConversationState)
    
    # Initialize agents
    supervisor = get_supervisor_agent()
    info_agent = get_info_agent()
    booking_agent = get_booking_agent()
    cancellation_agent = get_cancellation_agent()
    rescheduling_agent = get_rescheduling_agent()
    
    # Node functions
    def supervisor_node(state: ConversationState):
        result = supervisor.invoke({"messages": state["messages"]})
        return {"intent": result.intent, "next_agent": result.next_agent}
        
    def info_node(state: ConversationState):
        result = info_agent.invoke({"messages": state["messages"]})
        return {"messages": [result["messages"][-1]]}
        
    def booking_node(state: ConversationState):
        result = booking_agent.invoke({"messages": state["messages"]})
        return {"messages": [result["messages"][-1]]}
        
    def cancellation_node(state: ConversationState):
        result = cancellation_agent.invoke({"messages": state["messages"]})
        return {"messages": [result["messages"][-1]]}
        
    def rescheduling_node(state: ConversationState):
        result = rescheduling_agent.invoke({"messages": state["messages"]})
        return {"messages": [result["messages"][-1]]}

    # Add nodes
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("info_agent", info_node)
    workflow.add_node("booking_agent", booking_node)
    workflow.add_node("cancellation_agent", cancellation_node)
    workflow.add_node("rescheduling_agent", rescheduling_node)
    
    # Add routing logic
    workflow.add_edge(START, "supervisor")
    
    workflow.add_conditional_edges(
        "supervisor",
        lambda state: state["next_agent"],
        {
            "info_agent": "info_agent",
            "booking_agent": "booking_agent",
            "cancellation_agent": "cancellation_agent",
            "rescheduling_agent": "rescheduling_agent",
            "end": END
        }
    )
    
    # All agent responses lead back to END for this single-turn interaction model
    workflow.add_edge("info_agent", END)
    workflow.add_edge("booking_agent", END)
    workflow.add_edge("cancellation_agent", END)
    workflow.add_edge("rescheduling_agent", END)
    
    return workflow.compile()
