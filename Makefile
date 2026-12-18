.PHONY: duplex-demo

test:
	PYTHONPATH=src python3 -m unittest discover -s tests -v

demo:
	PYTHONPATH=src python3 examples/demo.py

dataset:
	PYTHONPATH=src python3 -m tide.generate data/d0 0

bench-parallel:
	PYTHONPATH=src python3 bench/parallel/run.py --policies scripted-dag,scripted-serial,zero,serial-heuristic,planner

dataset-dag:
	PYTHONPATH=src python3 -m tide.generate_dag data/d1_dag 0

train-planner:
	PYTHONPATH=src python3 -m tide.planner train --examples data/d1_dag/examples.jsonl --tasks data/d1_dag/tasks.jsonl --out models/tide-plan-v0

live-demo:
	PYTHONPATH=src python3 examples/live_loop_demo.py

voice-demo:
	PYTHONPATH=src python3 examples/voice_demo.py

browser-demo:
	PYTHONPATH=src python3 examples/browser_parallel_demo.py

bench-parallel-web:
	PYTHONPATH=src python3 bench/parallel_web/run.py --policies scripted-dag,scripted-serial,zero

speculation-demo:
	PYTHONPATH=src python3 examples/speculation_demo.py

bench-speculation:
	PYTHONPATH=src python3 bench/speculation/run.py --policies baseline,prep,pre_exec

duplex-demo:
	PYTHONPATH=src python3 examples/duplex_voice_demo.py
