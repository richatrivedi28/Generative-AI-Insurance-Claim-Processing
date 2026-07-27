# AI Insurance Claim Processing Agent

This project demonstrates an AI-powered insurance claim workflow built with **LangGraph** and a **Streamlit** frontend.

## Project Overview

The application processes insurance claims by:
- verifying required documents
- checking policy eligibility
- detecting potential fraud indicators
- generating a claim summary
- deciding whether to auto-approve, reject, or escalate for human review

The workflow uses a LangGraph state graph with parallel checks and conditional routing.

## Included Files

- `insurance_app.py` — Streamlit app for interactive claim processing
- `insurance_Code.py` — Python script version of the workflow with example claim tests
- `requirements.txt` — Python dependencies
- `sample_documents/` — sample claim documents for upload testing

## Requirements

- Python 3.12+ (recommended)
- OpenAI API key
- Required packages from `requirements.txt`

## Installation

1. Create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Set your OpenAI API key in the Streamlit app sidebar or create a `.env` file for notebook usage:

```text
OPENAI_API_KEY=your_api_key_here
```

## Run the Streamlit App

```powershell
streamlit run insurance_app.py
```

Open the link shown by Streamlit in your browser, enter your OpenAI API key, and submit claim details.

## Run the Python Script

```powershell
python insurance_Code.py
```

This script runs the same LangGraph workflow as the Streamlit app and prints sample claim results.

## Document Upload Notes

- Upload all required documents using the app's file uploader.
- Sample document filenames are recognized automatically:
  - `claim_form.txt`
  - `id_proof.txt`
  - `policy_document.txt`
  - `incident_report.txt`
- The app also previews the uploaded policy document and attempts to read the expiry date from it.

## Example Claim Scenarios

The Python script includes these sample cases:
1. Complete claim with valid documents → Auto Approve
2. Missing required documents → Reject
3. Suspicious/high-value claim → Human Approval
4. Expired policy → Reject
5. High-value claim with valid documents → Human Approval

## Notes

- The app uses `gpt-4o-mini` for claim summary and fraud explanation generation.
- Conditional routing is handled by LangGraph after the summary node completes.
- Human-in-the-loop review is supported for uncertain or high-risk claims.
