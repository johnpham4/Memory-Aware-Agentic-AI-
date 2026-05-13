PYTHONPATH=.

endpoint:
	uv run python -m src.main

cli-chat:
	uv run python -m src.cli chat

cli-ask:
	uv run python -m src.cli ask "$(q)"

cli-tools:
	uv run python -m src.cli tools "$(q)"

ui:
	uv run python -m app_ui.app

jupyter:
	uv run jupyter lab --port 9999

oracle:
	docker compose up oracle -d