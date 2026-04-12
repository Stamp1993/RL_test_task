#!/bin/sh
set -e

ollama serve &
OLLAMA_PID=$!

sleep 5
ollama pull qwen2.5-coder:7b

wait $OLLAMA_PID