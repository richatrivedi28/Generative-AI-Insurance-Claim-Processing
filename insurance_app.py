"""
Insurance Claim Processing Agent - Streamlit App
--------------------------------------------------
This app takes claim details from the user, runs them through a LangGraph workflow
(document check -> eligibility check -> fraud check -> summary -> decision),
and shows the result in a clean, interactive UI.

If the claim is "Pending Human Review", the app shows Approve/Reject buttons so a
human can make the final call (Human-in-the-Loop).
"""

import os
import traceback

import streamlit as st
from datetime import datetime
from dotenv import load_dotenv
from typing import List

from langchain_openai import ChatOpenAI
from insurance_Code import build_claim_graph, REQUIRED_DOCUMENTS, HIGH_AMOUNT_THRESHOLD


# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AI Insurance Claim Processor",
    page_icon="🛡️",
    layout="wide",
)

# A little bit of custom styling to make the app look more professional
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0rem;
    }
    .subtitle {
        color: #6b7280;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .status-approved {
        background-color: #16a34a22;
        border-left: 6px solid #16a34a;
        padding: 1rem;
        border-radius: 8px;
    }
    .status-rejected {
        background-color: #dc262622;
        border-left: 6px solid #dc2626;
        padding: 1rem;
        border-radius: 8px;
    }
    .status-pending {
        background-color: #f59e0b22;
        border-left: 6px solid #f59e0b;
        padding: 1rem;
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">🛡️ AI Insurance Claim Processing Agent</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Automated document check, eligibility check, fraud detection '
    'and claim decisioning — powered by LangGraph + GPT-4o-mini</div>',
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Load API key from .env if available
# ---------------------------------------------------------------------------

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), '.env'))

# ---------------------------------------------------------------------------
# Sidebar: API key input
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("🔑 Settings")
    api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        placeholder="sk-...",
        help="Your key is only used for this session and is never stored.",
    )
    st.caption("Get a key from https://platform.openai.com/api-keys")

    st.divider()
    st.header("ℹ️ About")
    st.write(
        "This assistant checks documents, policy eligibility and fraud risk for an "
        "insurance claim, then decides whether to auto-approve, reject, or send the "
        "claim for human review."
    )
    st.divider()
    st.write("Required documents for every claim:")
    st.write("- Claim form\n- ID proof\n- Policy document\n- Incident report")
    st.write("Sample upload filenames:")
    st.write("- claim_form.txt\n- id_proof.txt\n- policy_document.txt\n- incident_report.txt")


# ---------------------------------------------------------------------------
# Stop early if no API key has been entered yet
# ---------------------------------------------------------------------------

if not api_key:
    st.info("👈 Please enter your OpenAI API key in the sidebar to get started.")
    st.stop()

# Create the LLM using the key the user typed in
if not api_key:
    api_key = os.getenv("OPENAI_API_KEY")

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    api_key=api_key,
    openai_api_key=api_key,
)


def parse_policy_expiry_from_text(content: str):
    import re

    match = re.search(r"policy expiry date[:\s]*([0-9]{4}-[0-9]{2}-[0-9]{2})", content, re.IGNORECASE)
    if match:
        return match.group(1)
    return None


def read_uploaded_text(uploaded):
    try:
        raw = uploaded.getvalue()
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="ignore")
        return str(raw)
    except Exception:
        return ""


def parse_uploaded_documents(uploaded_files):
    mapping = {
        "claim_form": ["claim_form", "claim form"],
        "id_proof": ["id_proof", "id proof", "id", "idcard", "passport", "driver"],
        "policy_document": ["policy_document", "policy document", "policy"],
        "incident_report": ["incident_report", "incident report", "report"],
    }
    detected = set()
    parsed_expiry = None

    for uploaded in uploaded_files:
        file_name = uploaded.name.lower()
        for key, patterns in mapping.items():
            if any(pattern in file_name for pattern in patterns):
                detected.add(key)
                break

        try:
            text = read_uploaded_text(uploaded)
        except Exception:
            text = ""

        if not parsed_expiry and text:
            expiry_text = parse_policy_expiry_from_text(text)
            if expiry_text:
                parsed_expiry = expiry_text

        if not detected and text:
            lower_text = text.lower()
            if "incident report" in lower_text or "incident_report" in lower_text:
                detected.add("incident_report")
            if "policy document" in lower_text or "policy expiry" in lower_text:
                detected.add("policy_document")
            if "claim form" in lower_text or "claim_id" in lower_text:
                detected.add("claim_form")
            if "id proof" in lower_text or "pan" in lower_text or "passport" in lower_text:
                detected.add("id_proof")

    return list(detected), parsed_expiry


@st.cache_resource(show_spinner=False)
def build_graph():
    return build_claim_graph(llm)


claim_graph = build_graph()


# ---------------------------------------------------------------------------
# Claim Input Form
# ---------------------------------------------------------------------------

st.subheader("📋 Enter Claim Details")

with st.form("claim_form"):
    col1, col2 = st.columns(2)

    with col1:
        claim_id = st.text_input("Claim ID", value="CLM001")
        policy_number = st.text_input("Policy Number", value="POL-1001")
        claim_amount = st.number_input("Claim Amount (₹)", min_value=0, value=45000, step=1000)

    with col2:
        policy_expiry = st.date_input("Policy Expiry Date")
        st.write("Upload Supporting Documents")
        uploaded_files = st.file_uploader(
            "Upload one or more claim documents",
            type=["txt", "pdf"],
            accept_multiple_files=True,
            help="Upload claim form, ID proof, policy document, and incident report.",
        )

        if uploaded_files:
            st.success(f"Detected {len(uploaded_files)} uploaded document(s)")
            st.info(
                "Recommended sample filenames: claim_form.txt, id_proof.txt, policy_document.txt, incident_report.txt"
            )
            detected_docs, parsed_expiry = parse_uploaded_documents(uploaded_files)
            if detected_docs:
                st.write("Detected document types:", ", ".join(detected_docs))
                missing_docs = [doc for doc in REQUIRED_DOCUMENTS if doc not in detected_docs]
                if missing_docs:
                    st.warning("Missing document types: " + ", ".join(missing_docs))
            else:
                detected_docs = []
                st.warning("Could not automatically detect document types from filenames.")

            if parsed_expiry:
                st.success(f"Policy expiry date detected from uploaded policy document: {parsed_expiry}")
                st.write("You can leave the form value or update it if needed.")
            else:
                st.info("No policy expiry date was parsed from uploaded documents.")

            policy_pages = []
            for uploaded in uploaded_files:
                if "policy" in uploaded.name.lower() or "policy_document" in uploaded.name.lower() or "policy document" in uploaded.name.lower():
                    policy_pages.append((uploaded.name, read_uploaded_text(uploaded)))

            if policy_pages:
                st.markdown("**Policy document preview**")
                for name, content in policy_pages:
                    st.markdown(f"**{name}**")
                    st.code(content, language="text")
        else:
            parsed_expiry = None

        document_selection = st.multiselect(
            "Submit document types",
            REQUIRED_DOCUMENTS,
            default=detected_docs if uploaded_files else [],
            help="If file names do not match automatically, choose the documents you have supplied.",
        )

    claim_description = st.text_area(
        "Claim Description",
        value="Car windshield damaged in a hailstorm. Repair estimate attached.",
        height=100,
    )

    submitted = st.form_submit_button("🚀 Process Claim", use_container_width=True)


# ---------------------------------------------------------------------------
# Run the graph when the form is submitted
# ---------------------------------------------------------------------------

if submitted:
    if uploaded_files:
        documents_submitted = document_selection
        if parsed_expiry:
            policy_expiry = datetime.strptime(parsed_expiry, "%Y-%m-%d").date()
    else:
        documents_submitted = document_selection

    claim_input = {
        "claim_id": claim_id,
        "policy_number": policy_number,
        "claim_amount": claim_amount,
        "policy_expiry": policy_expiry.strftime("%Y-%m-%d"),
        "documents_submitted": documents_submitted,
        "claim_description": claim_description,
    }

    with st.spinner("Running claim through Document, Eligibility and Fraud checks..."):
        try:
            result = claim_graph.invoke(claim_input)
        except Exception as exc:
            st.error("Claim processing failed. See logs for details.")
            st.text(traceback.format_exc())
            result = None

    if result is not None:
        st.session_state.result = result


# ---------------------------------------------------------------------------
# Show results
# ---------------------------------------------------------------------------

if "result" in st.session_state:
    result = st.session_state.result

    st.divider()
    st.subheader("🧾 Claim Processing Result")

    # --- Individual agent outputs ---
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**📄 Document Check**")
        st.write(result["document_status"])
    with c2:
        st.markdown("**📅 Eligibility Check**")
        st.write(result["eligibility_status"])
    with c3:
        st.markdown("**🕵️ Fraud Risk**")
        st.write(f"**{result['fraud_risk']}**")
        with st.expander("Why?"):
            st.write(result["fraud_reason"])

    st.markdown("**📝 Claim Summary**")
    st.info(result["claim_summary"])

    # --- Final decision, color coded ---
    decision = result["decision"]

    if decision.startswith("Approved"):
        st.markdown(
            f'<div class="status-approved">✅ <b>Decision: {decision}</b><br>{result["decision_reason"]}</div>',
            unsafe_allow_html=True,
        )
    elif decision.startswith("Rejected"):
        st.markdown(
            f'<div class="status-rejected">❌ <b>Decision: {decision}</b><br>{result["decision_reason"]}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="status-pending">⏳ <b>Decision: Pending Human Review</b><br>{result["decision_reason"]}</div>',
            unsafe_allow_html=True,
        )

        # --- Human-in-the-Loop buttons ---
        st.write("")
        st.write("**A human reviewer needs to make the final call:**")
        col_a, col_b = st.columns(2)

        if col_a.button("✅ Approve Claim", use_container_width=True):
            st.session_state.result["decision"] = "Approved (by Human Reviewer)"
            st.session_state.result["decision_reason"] = "Manually approved after human review."
            st.rerun()

        if col_b.button("❌ Reject Claim", use_container_width=True):
            st.session_state.result["decision"] = "Rejected (by Human Reviewer)"
            st.session_state.result["decision_reason"] = "Manually rejected after human review."
            st.rerun()
