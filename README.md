# Eco de Salud

## Setup
1. python3 -m venv venv && source venv/bin/activate
2. pip install -r backend/requirements.txt

## Run Backend (Terminal 1)
cd backend && export GEMINI_API_KEY="YOUR_KEY" && uvicorn main:app --reload

## Run Frontend (Terminal 2)
cd frontend && python3 -m http.server 5500
