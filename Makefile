.PHONY: up test health

up:
	python start.py

test:
	python -m pytest task1-knowledge-brain/tests -v
	python -m pytest task2-inbox-agent/tests -v
	python -m pytest task3-meeting-to-scope/tests -v
	python -m pytest tests -v

health:
	python -c "import urllib.request; [print(u, urllib.request.urlopen(u).read().decode()) for u in ('http://127.0.0.1:8000/health', 'http://127.0.0.1:8001/health', 'http://127.0.0.1:8002/health', 'http://127.0.0.1:8003/health')]"
