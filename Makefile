.PHONY: test compile demo metadata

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

metadata:
	PYTHONPATH=src python3 -m weathernext2_starter.cli metadata
