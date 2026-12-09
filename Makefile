PYTHONPATH ?= src
PYTHON ?= python3

.PHONY: test demo bench fault-replay serve clean

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m orchard_spray_rank.cli demo

bench:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m orchard_spray_rank.cli bench --items 400

fault-replay:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m orchard_spray_rank.cli fault-replay

serve:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m orchard_spray_rank.cli serve --host 0.0.0.0 --port 8000

clean:
	rm -rf __pycache__ .pytest_cache src/orchard_spray_rank/__pycache__ tests/__pycache__
