test:
	PYTHONPATH=src python3 -m unittest discover -s tests -v

demo:
	PYTHONPATH=src python3 examples/demo.py

dataset:
	PYTHONPATH=src python3 -m tide.generate data/d0 0
