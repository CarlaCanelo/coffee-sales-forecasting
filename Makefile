.PHONY: setup test notebook lint clean

setup:
	python -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

notebook:
	.venv/bin/jupyter lab notebooks/coffee_sales_analysis.ipynb

test:
	.venv/bin/pytest tests/ -v --cov=src --cov-report=term-missing

lint:
	.venv/bin/ruff check src/ tests/

clean:
	find . -type f -name '*.pyc' -delete
	find . -type d -name '__pycache__' -delete
	find . -type d -name '.pytest_cache' -delete
	rm -rf .venv
