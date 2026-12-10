# Dynamic Demand Forecasting

## Overview
This project provides an intelligent, automated solution to accurately predict future demand and optimize inventory levels. By leveraging an AI-first strategy, we move beyond traditional, reactive methods to a proactive, data-driven approach. This solution is designed to be domain-agnostic, seamlessly adapting to the unique challenges of any client's supply chain, ensuring long-term scalability, security, and a significant competitive advantage.


## Technologies:

- **Cloud Provider:** - GCP
- **LLM provider** - NA
- **Tools/key services** - Prophet,fastapi,pydantic

## Prerequisites

- Python 3.8 or higher
- pip package manager

## Usage

1. Clone the repository:
   ```bash
   git clone [your-repository-url]
   cd dynamic-forecasting
   ```

2. Create and activate a virtual environment (recommended):
   ```bash
   # Windows
   python -m venv .venv
   .\.venv\Scripts\activate

   # Linux/MacOS
   python -m venv .venv
   source .venv/bin/activate
   ```

3. Install required packages:
   ```bash
   pip install fastapi uvicorn pandas prophet pydantic joblib
   ```


4. Start the backend server:
   ```bash
   uvicorn main:app --reload
   ```
   The API will be available at `http://localhost:8000`

5. Access the frontend:
   - Open `index.html` in your web browser
   - Use the interface to view forecasts and analyze predictions



