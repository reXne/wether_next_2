.PHONY: test compile demo mini-demo train-mini forecast-mini metadata

test:
	PYTHONPATH=src python3 -m unittest discover -s tests -v

compile:
	PYTHONPYCACHEPREFIX=.pycache PYTHONPATH=src python3 -m compileall -q src tests

demo:
	PYTHONPATH=src python3 -m weathernext2_starter.cli toy-fgn \
		--lat -33.45 \
		--lon -70.66 \
		--forecast-hour 24 \
		--members 16 \
		--output examples/toy_forecast.csv

mini-demo:
	PYTHONPATH=src python3 -m weathernext2_starter.cli mini-demo \
		--summary \
		--output examples/mini_forecast_summary.csv

train-mini:
	PYTHONPATH=src python3 -m weathernext2_starter.cli train-mini \
		--model-path artifacts/mini_weathernext2.npz

forecast-mini:
	PYTHONPATH=src python3 -m weathernext2_starter.cli forecast-mini \
		--model-path artifacts/mini_weathernext2.npz \
		--lat -33.45 \
		--lon -70.66 \
		--summary \
		--output examples/mini_forecast_summary.csv

metadata:
	PYTHONPATH=src python3 -m weathernext2_starter.cli metadata
