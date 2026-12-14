cat << 'EOF' > start.sh
#!/bin/bash
lsof -ti:8000 | xargs kill -9 2>/dev/null
lsof -ti:5500 | xargs kill -9 2>/dev/null

source .env
export GEMINI_API_KEY
source venv/bin/activate

(cd backend && uvicorn main:app --reload) &
(cd frontend && python3 -m http.server 5500) &

echo "Backend:  http://127.0.0.1:8000"
echo "Frontend: http://localhost:5500"
echo "Press Ctrl+C to stop both."
wait
EOF

chmod +x start.sh