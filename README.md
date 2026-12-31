# Smart Charging in Polderwijk

How does the choice of charging policy affect waiting times and peak cable loads? This discrete-event simulation models seven parking areas connected by ten cables. Cars arrive throughout the day, request a parking spot and charge at 6 kW. Solar output varies by hour and season.

## Run the example

```sh
docker build -t charging .
docker run --rm --network none charging
```

The example uses [synthetic data](example/) and summer solar generation at P6 and P7. The scheduler can pause a charging session when generation drops. With seeds 42 and 43, the two one-day runs average **740 arrivals** and **19 late completions**. These numbers are a quick way to check the installation.

To save the two CSV files on Linux or macOS, mount an output directory writable by your user.

```sh
mkdir -p output
docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD/output:/app/output" charging
```

In PowerShell with Docker Desktop, use Linux containers and run

```powershell
New-Item -ItemType Directory -Force -Path .\output | Out-Null
docker run --rm --network none --mount "type=bind,source=$($PWD.Path)\output,target=/app/output" charging
```

## Change the experiment

```sh
docker run --rm --network none charging python simulation.py --strategy fcfs --scenario no_solar --runs 3 --horizon 2 --seed 42
```

| Strategy | When charging starts |
| --- | --- |
| `base` | On arrival |
| `price` | At the cheapest feasible start time |
| `fcfs` | In queue order, once the cables have enough capacity |
| `elfs` | Among feasible cars, the one that must start soonest goes first |
| `preempt` | As in `elfs`, with interruptions when solar output falls |

Use `no_solar` as the baseline. For solar panels at P6 and P7, choose `p6p7_w` (winter) or `p6p7_s` (summer). To include P1 and P2 as well, choose `p1p2p6p7_w` or `p1p2p6p7_s`.

The Python CLI defaults to 10 runs of 30 days, starting at seed 42. Each run increments the seed by one. Files with the same strategy and scenario are overwritten. Use `--output-dir` to keep experiments separate.

- `cables_<strategy>_<scenario>.csv` reports peak absolute load and the share of time each cable spent above capacity. The model labels loads above 110% as a blackout and counts the remaining time above capacity as overload.
- `vehicles_<strategy>_<scenario>.csv` reports admissions, rejections and delays. A car counts as served once it gets a parking spot. Only sessions completed before the cutoff can count as late, so short runs can understate delays.

## Run with Python 3.12

In a virtual environment, install the dependencies and run the simulation or analysis directly.

```sh
python -m pip install -r requirements.txt
python simulation.py --strategy preempt --scenario p6p7_s --runs 2 --horizon 1 --seed 42
python output_analysis.py --strategy preempt --metric 'delayed(%)' --runs 10 --horizon 30 --seed 42 --output output/comparison.csv
```

The analysis compares each solar scenario with `no_solar` for `delayed(%)` or `non_served(%)`. Paired runs share seeds. Welch's test uses independent sets of seeds. The CSV gives the difference in percentage points (solar minus baseline) and a 95% confidence interval for each comparison.

## Use other data

Set `CHARGING_INPUT_DIR` or create an `input/` directory next to `simulation.py`. Otherwise the simulation reads `example/`. The three distribution files use semicolons and a decimal comma. Match the headers in the examples.

- `arrival_hours.csv` lists hours 0 to 23 in order.
- `charging_volume.csv` gives energy demand in kWh.
- `connection_time.csv` gives connection duration in hours.

The weights in `Share of charging transactions` are normalised on load. For solar generation, supply 24 hourly rows of `winterAVG` and `zomerAVG` starting at midnight. The loader checks sheet `zon` in `solar.xlsx` first, then falls back to `solar.csv` if the workbook is absent.

To use local inputs without rebuilding the image, add `-v "$PWD/input:/data:ro" -e CHARGING_INPUT_DIR=/data` before the image name in the Docker command.

## Tests

```sh
docker run --rm --network none charging python -m unittest discover -s tests -v
docker run --rm --network none charging python -m verification.check_matrix
```

One [regression test](tests/test_events.py) pauses a one-hour charge at minute 15 and resumes it at minute 20. The old completion event still fires at minute 60. The cable should remain loaded until minute 65.

The [CI workflow](.github/workflows/ci.yml) runs the tests, replays all 25 strategy and scenario combinations, compares the CSV files from two runs and checks the analysis output.
