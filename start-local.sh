#!/usr/bin/env bash
set -e
echo "Start backend in terminal 1:"
echo "  cd backend && source .venv/bin/activate && uvicorn app.main:app --reload --host 0.0.0.0 --port 8000"
echo
echo "Start frontend in terminal 2:"
echo "  cd frontend && npm install && npm run dev -- --host 0.0.0.0"
