COAST-Imaging-Sim
=================

This module renders imagery from an explicit Planner trajectory.

Config belongs under `configs/imaging/`. Runtime outputs belong under `runs/imaging/run_*`.

Use one of these inputs:

```powershell
$env:PYTHONPATH="modules/COAST-Imaging-Sim"; python -m coast_imaging_sim.main --trajectory-csv runs/planner/run_xxx/trajectory_1hz.csv
$env:PYTHONPATH="modules/COAST-Imaging-Sim"; python -m coast_imaging_sim.main --planner-run runs/planner/run_xxx
$env:PYTHONPATH="modules/COAST-Imaging-Sim"; python -m coast_imaging_sim.main --latest-planner-run
```

`--latest-planner-run` is a convenience flag for local iteration; reproducible runs should pass `--trajectory-csv` or `--planner-run`.
