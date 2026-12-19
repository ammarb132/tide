.PHONY: bench-ground ground-demo ground-test duplex-demo dataset-gate train-gate bench-gate gate-demo dataset-verifier train-verifier bench-verifier verifier-demo dataset-planner train-planner-v1 bench-planner planner-demo bench-conductor conductor-demo conductor-check dataset-stream-intent train-stream-intent bench-stream-intent stream-intent-demo dataset-critic train-critic bench-critic critic-demo dataset-world train-world bench-world world-demo dataset-gate-v2 train-gate-v2 bench-gate-v2 gate-v2-demo dataset-flywheel flywheel-audit bench-flywheel flywheel-demo train-selector bench-select selector-demo dataset-d0 d0-audit d0-stats d0-demo bench-d0 plancheck-train plancheck-bench plancheck-demo plancheck-test train-selector-v1 bench-select-v1 selector-v1-demo selector-v1-test bench-pointer pointer-demo pointer-test bench-vision vision-demo vision-test bench-ocr ocr-demo ocr-test bench-feedback feedback-demo feedback-test

PYTHON ?= python3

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

dataset-gate:
	PYTHONPATH=src $(PYTHON) -m tide.generate_gate data/d2_gate 0

train-gate:
	PYTHONPATH=src $(PYTHON) -m tide.gate_v1 train --data data/d2_gate/examples.jsonl --out models/tide-gate-v1 --seed 0

bench-gate:
	PYTHONPATH=src:. $(PYTHON) -m bench.gate.run --out bench/gate/out

gate-demo:
	PYTHONPATH=src $(PYTHON) examples/gate_v1_demo.py

dataset-verifier:
	PYTHONPATH=src $(PYTHON) -m tide.generate_verifier data/d3_verifier 0

train-verifier:
	PYTHONPATH=src $(PYTHON) -m tide.verifier train --data data/d3_verifier/examples.jsonl --out models/tide-verifier-v0 --seed 0

bench-verifier:
	PYTHONPATH=src:. $(PYTHON) -m bench.verifier.run --out bench/verifier/out

verifier-demo:
	PYTHONPATH=src $(PYTHON) examples/verifier_v0_demo.py

dataset-planner:
	PYTHONPATH=src $(PYTHON) -m tide.generate_planner data/d4_planner 0

train-planner-v1:
	PYTHONPATH=src $(PYTHON) -m tide.planner_v1 train --data data/d4_planner/examples.jsonl --out models/tide-plan-v1 --seed 0

bench-planner:
	PYTHONPATH=src:. $(PYTHON) -m bench.planner.run --out bench/planner/out

planner-demo:
	PYTHONPATH=src $(PYTHON) examples/planner_v1_demo.py

bench-conductor:
	PYTHONPATH=src:. $(PYTHON) -m bench.conductor.run --out bench/conductor/out

conductor-demo:
	PYTHONPATH=src $(PYTHON) examples/conductor_demo.py

conductor-check:
	PYTHONPATH=src $(PYTHON) -m tide.conductor --check

dataset-stream-intent:
	PYTHONPATH=src $(PYTHON) -m tide.generate_stream_intent data/d5_stream_intent 0

train-stream-intent:
	PYTHONPATH=src $(PYTHON) -m tide.stream_intent train --data data/d5_stream_intent/examples.jsonl --out models/tide-intent-v0 --seed 0

bench-stream-intent:
	PYTHONPATH=src:. $(PYTHON) -m bench.stream_intent.run --out bench/stream_intent/out

stream-intent-demo:
	PYTHONPATH=src $(PYTHON) examples/stream_intent_demo.py

dataset-critic:
	PYTHONPATH=src $(PYTHON) -m tide.generate_critic --out data/d6_critic --seed 0

train-critic:
	PYTHONPATH=src $(PYTHON) -m tide.critic --train data/d6_critic/examples.jsonl --out models/tide-critic-v0 --seed 0

bench-critic:
	PYTHONPATH=src:. $(PYTHON) -m bench.critic.run --out bench/critic/out

critic-demo:
	PYTHONPATH=src $(PYTHON) examples/critic_v0_demo.py --json

dataset-world:
	PYTHONPATH=src $(PYTHON) -m tide.generate_world --out data/d7_world --seed 0

train-world:
	PYTHONPATH=src $(PYTHON) -m tide.world_model --train --data data/d7_world --out models/tide-world-v0 --seed 0

bench-world:
	PYTHONPATH=src:. $(PYTHON) -m bench.world.run --out bench/world/out

world-demo:
	PYTHONPATH=src $(PYTHON) examples/world_v0_demo.py --json

dataset-gate-v2:
	PYTHONPATH=src $(PYTHON) -m tide.generate_gate_v2 --out data/d8_gate_v2 --seed 0

train-gate-v2:
	PYTHONPATH=src $(PYTHON) -m tide.gate_v2 train --data data/d8_gate_v2 --out models/tide-gate-v2 --seed 0

bench-gate-v2:
	PYTHONPATH=src:. $(PYTHON) -m bench.gate_v2.run --out bench/gate_v2/out

gate-v2-demo:
	PYTHONPATH=src $(PYTHON) examples/gate_v2_demo.py

dataset-flywheel:
	PYTHONPATH=src $(PYTHON) -m tide.flywheel sample --out data/d9_flywheel --seed 0

flywheel-audit:
	PYTHONPATH=src $(PYTHON) -m tide.flywheel audit --dir data/d9_flywheel

bench-flywheel:
	PYTHONPATH=src:. $(PYTHON) -m bench.flywheel.run --out bench/flywheel/out

flywheel-demo:
	PYTHONPATH=src $(PYTHON) examples/flywheel_demo.py --json

train-selector:
	PYTHONPATH=src $(PYTHON) -m tide.selector train --flywheel-dir data/d9_flywheel --out-dir models/tide-select-v0 --seed 0

bench-select:
	PYTHONPATH=src:. $(PYTHON) -m bench.select.run --out bench/select/out

selector-demo:
	PYTHONPATH=src $(PYTHON) examples/selector_v0_demo.py --json

dataset-d0:
	PYTHONPATH=src $(PYTHON) -m tide.generate_d0 --out data/d10_d0 --seed 0 --groups-per-cell 400 --chunk-size 500

d0-audit:
	PYTHONPATH=src $(PYTHON) -m tide.d0 audit --dir data/d10_d0

d0-stats:
	PYTHONPATH=src $(PYTHON) -m tide.d0 stats --dir data/d10_d0

d0-demo:
	PYTHONPATH=src $(PYTHON) examples/d0_corpus_demo.py --json

bench-d0:
	PYTHONPATH=src:. $(PYTHON) -m bench.d0.run --out bench/d0/out

plancheck-train:
	PYTHONPATH=src $(PYTHON) -m tide.plancheck train --data data/d10_d0 --out models/tide-plancheck-v0 --seed 0

plancheck-bench:
	PYTHONPATH=src:. $(PYTHON) -m bench.plancheck.run --out bench/plancheck/out

plancheck-demo:
	PYTHONPATH=src $(PYTHON) examples/plancheck_v0_demo.py --json

plancheck-test:
	PYTHONPATH=src:. $(PYTHON) -m unittest discover -s tests -p "test_plancheck.py" -v

train-selector-v1:
	PYTHONPATH=src $(PYTHON) -m tide.selector_v1 train --data data/d10_d0 --out models/tide-select-v1 --seed 0

bench-select-v1:
	PYTHONPATH=src:. $(PYTHON) -m bench.select_v1.run --out bench/select_v1/out

selector-v1-demo:
	PYTHONPATH=src $(PYTHON) examples/selector_v1_demo.py --json

selector-v1-test:
	PYTHONPATH=src:. $(PYTHON) -m unittest discover -s tests -p "test_selector_v1.py" -v

# Round 22 — tide-pointer-v0 / locked tb-pointer-v0.1 (offline simulator; never moves the real cursor)
bench-pointer:
	PYTHONPATH=src:. $(PYTHON) -m bench.pointer.run --out bench/pointer/out

pointer-demo:
	PYTHONPATH=src $(PYTHON) examples/pointer_v0_demo.py --json

pointer-test:
	PYTHONPATH=src:. $(PYTHON) -m unittest discover -s tests -p "test_pointer.py" -v

# Round 23 — tide-vision-v0 / locked tb-vision-v0.1 (offline synthetic raster; never captures the screen)
bench-vision:
	PYTHONPATH=src:. $(PYTHON) -m bench.vision.run --out bench/vision/out

vision-demo:
	PYTHONPATH=src $(PYTHON) examples/vision_v0_demo.py --json

vision-test:
	PYTHONPATH=src:. $(PYTHON) -m unittest discover -s tests -p "test_vision.py" -v

# Round 24 — tide-ocr-v0 / locked tb-ocr-v0.1 (offline synthetic OCR; never captures the screen)
bench-ocr:
	PYTHONPATH=src:. $(PYTHON) -m bench.ocr.run --out bench/ocr/out

ocr-demo:
	PYTHONPATH=src $(PYTHON) examples/ocr_v0_demo.py --json

ocr-test:
	PYTHONPATH=src:. $(PYTHON) -m unittest discover -s tests -p "test_ocr.py" -v

# Round 25 — tide-ground-v0 / locked tb-ground-v0.1 (offline synthetic grounding; never clicks)
bench-ground:
	PYTHONPATH=src:. $(PYTHON) -m bench.ground.run --out bench/ground/out

ground-demo:
	PYTHONPATH=src $(PYTHON) examples/ground_v0_demo.py --json

ground-test:
	PYTHONPATH=src:. $(PYTHON) -m unittest discover -s tests -p "test_ground.py" -v

# Round 26 — tide-feedback-v0 / locked tb-feedback-v0.1 (offline synthetic verification; never captures or clicks)
bench-feedback:
	PYTHONPATH=src:. $(PYTHON) -m bench.feedback.run

feedback-demo:
	PYTHONPATH=src:. $(PYTHON) examples/feedback_v0_demo.py --json

feedback-test:
	PYTHONPATH=src:. $(PYTHON) -m unittest discover -s tests -p "test_feedback.py" -v
