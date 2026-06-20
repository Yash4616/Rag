.PHONY: help up down logs db-migrate ingest dev ui eval-retrieval eval-generation test lint typecheck demo-tunnel

help:
	@echo "up           - start Postgres (pgvector) in Docker"
	@echo "down         - stop containers"
	@echo "db-migrate   - apply db/schema.sql (idempotent)"
	@echo "ingest       - load data/raw -> chunk -> embed -> pgvector"
	@echo "dev          - run FastAPI (uvicorn) on :8000 (native, uses GPU)"
	@echo "ui           - run the React/TS demo UI (Vite) on :5173"
	@echo "eval-retrieval   - recall@k / MRR / NDCG@10 -> docs/EVAL_LOG.md"
	@echo "eval-generation  - generation metrics (local LLM judge) -> docs/EVAL_LOG.md"
	@echo "test         - pytest"
	@echo "demo-tunnel  - expose :8000 via cloudflared"

up:
	docker compose up -d

down:
	docker compose down

logs:
	docker compose logs -f db

db-migrate:
	docker compose exec -T db psql -U rag -d rag < db/schema.sql

ingest:
	python -m app.ingest.pipeline

dev:
	python -m app.api.main

ui:
	cd frontend && npm install && npm run dev

eval-retrieval:
	python -m eval.run_eval --retrieval

eval-generation:
	python -m eval.run_eval --generation

test:
	pytest -q

lint:
	ruff check .

typecheck:
	mypy app eval

demo-tunnel:
	cloudflared tunnel --url http://localhost:8000
