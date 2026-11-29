#!/bin/sh
# Container entrypoint: `api` (migrate + serve), `ui`, `ingest`, `mcp`, or any command.
set -e
case "${1:-api}" in
  api)
    python -m letterlens.db.migrate
    exec uvicorn letterlens.api.main:app --host 0.0.0.0 --port 8000
    ;;
  ui)
    exec streamlit run src/letterlens/ui/app.py \
      --server.address 0.0.0.0 --server.port 8501 --server.headless true
    ;;
  ingest)
    python -m letterlens.db.migrate
    exec python -m letterlens.ingestion --index "${INDEX:-section_1600}"
    ;;
  mcp)
    exec python -m letterlens.mcp_server --transport http
    ;;
  *)
    exec "$@"
    ;;
esac
