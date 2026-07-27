"""
Insurance Claim Processing Agent - Python Script
-----------------------------------------------
This script converts the notebook workflow into a runnable Python module.
It builds the LangGraph workflow, runs example claim scenarios, and prints the results.
"""

import os
from datetime import datetime
from typing import TypedDict, List

from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

# Load the API key from the .env file when running as a script.
load_dotenv()

llm = None

def build_claim_graph(llm_obj: ChatOpenAI):
    global llm
    llm = llm_obj

    workflow = StateGraph(ClaimState)

    # Register all the nodes (agents)
    workflow.add_node("document_verification", document_verification_agent)
    workflow.add_node("eligibility_check", eligibility_check_agent)
    workflow.add_node("fraud_detection", fraud_detection_agent)
    workflow.add_node("claim_summary", claim_summary_agent)
    workflow.add_node("auto_approve", auto_approve_agent)
    workflow.add_node("reject", reject_agent)
    workflow.add_node("human_approval", human_approval_agent)

    # Parallel execution: all three checks start right after START
    workflow.add_edge(START, "document_verification")
    workflow.add_edge(START, "eligibility_check")
    workflow.add_edge(START, "fraud_detection")

    # All three checks must finish before claim_summary runs
    workflow.add_edge("document_verification", "claim_summary")
    workflow.add_edge("eligibility_check", "claim_summary")
    workflow.add_edge("fraud_detection", "claim_summary")

    # Conditional routing after the summary is generated
    workflow.add_conditional_edges(
        "claim_summary",
        route_after_summary,
        {
            "auto_approve": "auto_approve",
            "reject": "reject",
            "human_approval": "human_approval",
        },
    )

    # All final nodes end the graph
    workflow.add_edge("auto_approve", END)
    workflow.add_edge("reject", END)
    workflow.add_edge("human_approval", END)

    return workflow.compile()


def create_llm():
    return ChatOpenAI(model="gpt-4o-mini", temperature=0)


class ClaimState(TypedDict):
    # ---- Input fields (filled by the user) ----
    claim_id: str
    policy_number: str
    claim_amount: float
    policy_expiry: str          # format: YYYY-MM-DD
    documents_submitted: List[str]
    claim_description: str

    # ---- Output fields (filled by our agents) ----
    document_status: str
    eligibility_status: str
    fraud_risk: str
    fraud_reason: str
    claim_summary: str
    decision: str
    decision_reason: str


# These are the documents we require for every claim
REQUIRED_DOCUMENTS = ["claim_form", "id_proof", "policy_document", "incident_report"]

# Words that often show up in suspicious claim descriptions
SUSPICIOUS_KEYWORDS = ["cash payment", "no witness", "no witnesses", "unclear", "lost receipt", "no receipt"]

# Any claim above this amount is treated as "high value"
HIGH_AMOUNT_THRESHOLD = 500000


def document_verification_agent(state: ClaimState):
    submitted = state["documents_submitted"]

    # Find out which required documents are missing
    missing_docs = [doc for doc in REQUIRED_DOCUMENTS if doc not in submitted]

    if missing_docs:
        status = f"Incomplete - Missing: {', '.join(missing_docs)}"
    else:
        status = "Complete - All required documents submitted"

    print("[Document Verification]", status)
    return {"document_status": status}


def eligibility_check_agent(state: ClaimState):
    expiry_date = datetime.strptime(state["policy_expiry"], "%Y-%m-%d")
    today = datetime.now()

    if expiry_date < today:
        status = "Not Eligible - Policy has expired"
    else:
        status = "Eligible - Policy is active"

    print("[Eligibility Check]", status)
    return {"eligibility_status": status}


def fraud_detection_agent(state: ClaimState):
    amount = state["claim_amount"]
    description = state["claim_description"].lower()

    risk_score = 0
    reasons = []

    # Rule 1: very high claim amount is a bit suspicious
    if amount > HIGH_AMOUNT_THRESHOLD:
        risk_score += 2
        reasons.append("Claim amount is unusually high")

    # Rule 2: suspicious wording in the claim description
    for keyword in SUSPICIOUS_KEYWORDS:
        if keyword in description:
            risk_score += 1
            reasons.append(f"Suspicious phrase found: '{keyword}'")

    # Turn the score into a simple risk level
    if risk_score >= 2:
        fraud_risk = "High"
    elif risk_score == 1:
        fraud_risk = "Medium"
    else:
        fraud_risk = "Low"

    prompt = f"""You are a fraud detection assistant for an insurance company.

    Claim amount: {amount}
    Claim description: {state['claim_description']}
    Rule based risk level: {fraud_risk}
    Flags found: {reasons if reasons else 'None'}

    In 2-3 short sentences, explain why this claim has this risk level."""

    explanation = llm.invoke(prompt).content

    reason_text = "; ".join(reasons) if reasons else "No red flags detected"
    full_reason = f"{reason_text}. {explanation}"

    print("[Fraud Detection]", fraud_risk, "-", reason_text)
    return {"fraud_risk": fraud_risk, "fraud_reason": full_reason}


def claim_summary_agent(state: ClaimState):
    prompt = f"""Write a short, clear claim summary (4-5 sentences) for an insurance officer.

    Claim ID: {state['claim_id']}
    Policy Number: {state['policy_number']}
    Claim Amount: {state['claim_amount']}
    Description: {state['claim_description']}

    Document Status: {state['document_status']}
    Eligibility Status: {state['eligibility_status']}
    Fraud Risk: {state['fraud_risk']} ({state['fraud_reason']})

    Keep it simple and professional."""

    summary = llm.invoke(prompt).content
    print("[Claim Summary] generated")
    return {"claim_summary": summary}


def route_after_summary(state: ClaimState):
    # Reject immediately if documents are missing or policy is expired
    if "Incomplete" in state["document_status"]:
        return "reject"
    if "Not Eligible" in state["eligibility_status"]:
        return "reject"

    # High fraud risk always needs a human to look at it
    if state["fraud_risk"] == "High":
        return "human_approval"

    # Very high value claims need human approval, even if fraud risk is low/medium
    if state["claim_amount"] > HIGH_AMOUNT_THRESHOLD:
        return "human_approval"

    # Medium risk + large-ish amount also goes to a human
    if state["fraud_risk"] == "Medium" and state["claim_amount"] > 300000:
        return "human_approval"

    # Otherwise, it is safe to auto-approve
    return "auto_approve"


def auto_approve_agent(state: ClaimState):
    print("[Decision] Auto Approved")
    return {
        "decision": "Approved",
        "decision_reason": "All documents verified, policy is eligible, and fraud risk is low.",
    }


def reject_agent(state: ClaimState):
    reasons = []
    if "Incomplete" in state["document_status"]:
        reasons.append(state["document_status"])
    if "Not Eligible" in state["eligibility_status"]:
        reasons.append(state["eligibility_status"])

    print("[Decision] Rejected")
    return {
        "decision": "Rejected",
        "decision_reason": "; ".join(reasons) if reasons else "Claim did not meet requirements.",
    }


def human_approval_agent(state: ClaimState):
    print("[Decision] Sent for Human Approval")
    return {
        "decision": "Pending Human Review",
        "decision_reason": f"Fraud risk is {state['fraud_risk']} and/or claim amount is high, "
                            f"so a human reviewer must approve or reject this claim.",
    }


if __name__ == "__main__":
    llm = create_llm()
    claim_graph = build_claim_graph(llm)
    print("Graph built successfully!")

    # Example claims
    claim_1 = {
        "claim_id": "CLM001",
        "policy_number": "POL-1001",
        "claim_amount": 90000,
        "policy_expiry": "2027-01-01",
        "documents_submitted": ["claim_form", "id_proof", "policy_document", "incident_report"],
        "claim_description": "Car windshield damaged in a hailstorm. Repair estimate attached.",
    }

    claim_2 = {
        "claim_id": "CLM002",
        "policy_number": "POL-1002",
        "claim_amount": 30000,
        "policy_expiry": "2027-01-01",
        "documents_submitted": ["claim_form", "id_proof"],
        "claim_description": "Minor accident, bumper damage.",
    }

    claim_3 = {
        "claim_id": "CLM003",
        "policy_number": "POL-1003",
        "claim_amount": 620000,
        "policy_expiry": "2027-01-01",
        "documents_submitted": ["claim_form", "id_proof", "policy_document", "incident_report"],
        "claim_description": "Jewelry stolen from car, no witnesses, paid a local agent in cash to file a report.",
    }

    claim_4 = {
        "claim_id": "CLM004",
        "policy_number": "POL-1004",
        "claim_amount": 25000,
        "policy_expiry": "2027-01-01",
        "documents_submitted": ["claim_form", "id_proof", "policy_document", "incident_report"],
        "claim_description": "Water damage to kitchen due to pipe burst.",
    }

    claim_5 = {
        "claim_id": "CLM005",
        "policy_number": "POL-1005",
        "claim_amount": 900000,
        "policy_expiry": "2027-06-01",
        "documents_submitted": ["claim_form", "id_proof", "policy_document", "incident_report"],
        "claim_description": "House fire caused major structural damage, full renovation needed.",
    }

    for index, claim in enumerate([claim_1, claim_2, claim_3, claim_4, claim_5], start=1):
        print(f"\n--- Test Case {index} ---")
        result = claim_graph.invoke(claim)
        print("FINAL DECISION:", result["decision"])
        print("REASON:", result["decision_reason"])
        if "claim_summary" in result:
            print("SUMMARY:\n", result["claim_summary"])
        if "fraud_risk" in result:
            print("FRAUD RISK:", result["fraud_risk"])
