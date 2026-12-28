.PHONY: test demo install

install:
	python -m pip install -e ".[dev]"

test:
	PYTHONPATH=src python -m unittest discover -s tests -v

demo:
	PYTHONPATH=src python -m aqfactor_eval demo --out-dir demo_output
