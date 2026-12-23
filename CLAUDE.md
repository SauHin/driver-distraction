# Driver distraction detection

Final project of COMP6826001 Deep Learning, BINUS University, academic year 2026/2027.
The system detects driver distraction with an RGB camera, live.
The deliverables are a working application and a technical report.

## Read first

- `docs/PLAN.md`: the plan, the gates, and the decisions of the owner.
- `docs/LITERATURE.md`: the papers with their methods, splits, metrics, and scores.
- `docs/starter/guideline.docx`: the course guideline. It is the authority on the deliverables.
- `docs/starter/BRIEF.md`: the way of work and the lessons from the earlier project.
- `docs/AI_LOG.md`: the AI usage log.

The folder `docs/starter/` and the file `docs/AI_LOG.md` are not in git.

## State on 2026-11-17

- Phase 0 is complete. R1 passed gate G1. See `results/replication/scores.md`.
- Phase 2 ran B0 and E1 to E4 on the Colab L4, one run at a time (decision D13). See `results/development/`.
- The owner approved one model for `best` and `live` (decision D19). Phase 3 trained it with `configs/final_deit3_small_noflip.json`.
- The final evaluation scored the test drivers. See `results/final/scores.md`. Only the steps of PLAN section 9 read them again (decision D20).
- The public ViT-DD weights, face crops, and emotion labels do not download. See `results/vitdd_public_files.md`.
- The owner selected StateFarm as the only dataset. AUC v2 is cancelled (decision D7).
- The replication target is R1, the standard ViT of the ViT-DD paper, with the public split by driver (decision D9).
- The development folds come from `splits/statefarm_v2.json` (decision D8).

## Way of work

1. Replicate the paper result first. `docs/PLAN.md` gives the target and the gate.
2. If the replication passes the gate, start the development phase.
3. If the replication fails the gate, stop. Report the numbers to the owner. The owner decides the next step.
4. Do the smallest change that fully does the task. Use the code of the repository before new code.

## Fixed rules

- Never write, estimate, or fill in a metric, a training time, or a result. Every number comes from a saved result file. Write `TBD` until a result exists.
- The owner decides the class mapping, the labels, the targets, and each change to the experiment design.
- Split by driver before all other data work. Keep the tests for this rule green.
- The test drivers are locked. `docs/PLAN.md` names the only two points that score them.
- Fit thresholds and other statistics on training or validation drivers only.
- Do not put dataset images, or data derived from them, in git or in public material.
- Do not record a person in a car that moves. Record in a parked car only.
- Add an entry to `docs/AI_LOG.md` for each session that makes project material.

## Work with the owner

- Reply to the owner in Indonesian. Write documents and code comments in plain English.
- Decide the choices that the facts can compare. Record each such decision in `docs/PLAN.md`.
- Ask the owner about each large choice with a multiple-choice question.
- Each question gives a recommendation, and the gain and the loss of each option.
- Tell the owner what was not done and what was not checked.

## Data rules

- StateFarm comes from Kaggle under the competition rules. Do not share its files.
- Own recordings need the consent of each person. They stay private.
- Map the labels of own recordings to the StateFarm codes by class name.
- Raw data lives in `data/`. Run output lives in `runs/`. These two folders are not in git.

## Code rules

- Core logic lives in the Python package `ddd` in git.
- A notebook only mounts Drive, pulls the repository, installs the package, and starts scripts.
- Exception: the notebooks `notebooks/01_*` to `12_*` and the pilot hold their own code, for the lecturer (decision D53). See section 17 of `docs/PLAN.md`.
- Those notebooks train inside their cells, with no `nohup` and no check cell (decision P35).
- Their text is Indonesian, with the common machine learning terms in English (decision D60). Follow the video script of the owner.
- `data/notebook_build/build.py` writes those notebooks, and it is not in git. Change the cells there, build, and run `tests/test_notebooks.py`.
- After a notebook ran on Colab, do not build it again over the executed file.
- Each run reads one config file.
- Each run folder holds the config, the metrics, the history of each epoch, the GPU type, the library versions, and the git commit.
- Save a checkpoint after each epoch. A run must continue after a disconnect.
- Start long jobs in the background and write the logs to Drive.
- New logic with a branch, a loop, or a metric gets one small test.

## Documents

- A hook lints each Markdown file for plain English.
- Keep each sentence at 25 words or fewer. End each table cell and each list item with a period.
- Use the word "check" only, and the word "config" only. The linter counts their synonyms as errors.

## Commands

Run the commands from the root of the repository. On Windows, use `.venv/Scripts/python` for `python`.

```
python -m venv .venv
python -m pip install -e ".[test,train,app,report,notebook]"
python -m pytest -q
python -m pytest -q tests/test_notebooks.py
python scripts/make_split.py
python scripts/audit_statefarm.py
python scripts/make_manifest.py data/raw/statefarm data/manifests/statefarm.csv
python scripts/make_manifest.py data/raw/statefarm data/manifests/statefarm.csv --check
python scripts/train.py configs/r1_vit.json
python scripts/train.py configs/b0.json --fold 0
python scripts/run_queue.py configs/queue_phase2.txt --runs runs --logs logs
python scripts/summarize_folds.py "G:/My Drive/driver-distraction/runs" b0
python scripts/score_gray.py "G:/My Drive/driver-distraction/runs" b0
python scripts/measure_speed.py configs/e1_deit3_small.json configs/e1_resnet50.json
python scripts/record_speed.py runs/RUN_NAME --key laptop
python app/live.py 0
python app/fleet.py
python app/fleet.py own=data/own/rec_20261125T155330_realtime.mp4 --mirror
python app/live.py VIDEO.mp4 --no-show
python scripts/make_demo_video.py all
python scripts/plot_figures.py
python scripts/bootstrap_drivers.py results/final/final_deit3_small_noflip_test_drivers.csv results/replication/r1_vit_s42_test_drivers.csv
python scripts/check_numbers.py docs/report/draft.md
python scripts/make_demo_video.py all --test
python app/live.py --driver p002
python scripts/label_video.py VIDEO.mp4
python scripts/score_own.py runs/live_logs/LOG.csv
```

- `make_demo_video.py` makes a video of each development driver in `data/demo/`, with the classes c0 to c9 in order.
- With `--test`, `make_demo_video.py` makes the videos of the test drivers. It opens the test lock one time (decision D23).
- `app/live.py --driver p002` plays the demo video of one driver with its true classes. Each frame stays 0.5 seconds.
- A test driver uses the final model. A development driver uses the fold model with that driver in its validation part.
- Press space to pause a video. The option `--frame-seconds` changes the time of each frame.

- `app/live.py` runs the live application on a camera number, a video file, or an image file. Press q to stop.
- `app/fleet.py` is the fleet monitor of decision D27. Open http://127.0.0.1:8000 in a browser. Press ctrl+c to stop.
- A tour of 6 steps in English and Indonesian opens on the monitor before the first trip (decision D46). The button "?" opens it again.
- The last step of the tour, or the button "Start", starts the first trip. Before it, no video plays. "Try the model" is at `/try`.
- "Try the model" scores the camera of the browser or a photo with the final model. It saves no image (decision P27).
- With no source, `app/fleet.py` plays the demo videos of the 8 test drivers. It writes a log of each driver to `runs/fleet/`.
- Each source of `app/fleet.py` adds a driver after the 8 test drivers. `NAME=SOURCE` gives a short name. `--no-demo` drops the test drivers.
- An own video plays at its real speed. Its `_labels.csv` gives the true class on the tile. Use `--mirror` for the own car (decision D21).
- The button "Replay" starts all videos again as a new trip. Each trip has its own folder in `runs/fleet/`.
- The button "Model info" of `app/fleet.py` shows the model in use and all experiments. It reads the files in `results/` only.
- A click on a tile opens the detail page: the class scores live and the trip report.
- An alert stays open until the supervisor presses "Mark handled". `alerts.csv` of the session holds the response time of each alert.
- `app/live.py` reads `runs/final_deit3_small_noflip/` by default. Copy `config.json` and `last.pt` of that run from Drive.
- `app/live.py` writes a log to `runs/live_logs/`. The alert time of a video uses the position in the file.
- `label_video.py` plays a recording and writes `<video name>_labels.csv`. Number keys set the class at a frame.
- `score_own.py` scores a log of `app/live.py` with the column `true`. It writes `runs/own_scores/<log name>.json`, for a check only (decision D26).
- Press r in `app/live.py` to start and stop a recording of the camera. The files go to `--record-dir`, by default `data/own/`.
- In a right-hand-drive car, run `app/live.py` with `--mirror` (decision D21). `docs/recording/GUIDE.md` gives the camera position.

- `tests/test_notebooks.py` compares the first run of each notebook with `ddd`. With `FULL_NOTEBOOKS=1`, it runs all cells and all runs.
- `make_split.py` reads the public ViT-DD lists in `data/external/vitdd/annotations/SFDDD/`.
- `make_split.py` writes split v2. Use `--version v1` for split v1.
- `audit_statefarm.py` expects `data/raw/statefarm/driver_imgs_list.csv` and the class folders in `data/raw/statefarm/imgs/train/`.
- Use `--images` for another folder of class folders.
- The manifest lists image names. It stays in `data/` and not in git.
- `notebooks/colab_runner.ipynb` starts the scripts on Colab.
- `train.py` continues a run from `last.pt` in its run folder.
- The option `--fold` of `train.py` replaces the fold of the config. The run folder holds the config with the fold.
- `run_queue.py` trains the runs of a queue file one at a time. It skips each run with a `metrics.json`.
- `summarize_folds.py` copies the files of the 3 fold runs to `results/development/` and writes their mean scores.
- `score_gray.py` scores the 3 fold runs on their validation drivers in color and in gray scale. It writes the tables of each class and each driver too.
- `measure_speed.py` measures the processed frames per second of each config on this computer. It writes `results/development/speed_laptop.json`.
- `evaluate_changes.py` scores a run on changed test images, for step 5 of PLAN section 9. Each call opens the test lock one time.
- `plot_figures.py` makes the report figures in `results/figures/` from the result files.
- `bootstrap_drivers.py` reads saved driver tables only. It does not open the test lock.
- `check_numbers.py` lists each decimal number of the report that no result file holds. Check each listed number by hand.
- A listed number can be a difference of two saved values, a value of a `history.csv` file, or an outside source.
- The options `--epochs`, `--max-steps`, and `--batch-size` of `train.py` are for speed measurements only.
- Code that reads the test drivers calls `ddd.splits.drivers` with `unlock_test=True` and a reason.

## Colab

The AI runs the Colab work through the Colab MCP server. Do not ask the owner to run notebook cells.

1. Call `open_colab_browser_connection`. Then read the open notebook with `get_cells`.
2. Run `!nvidia-smi` first. If the runtime has no GPU, ask the owner to change the runtime type to a GPU.
3. Copy the cells of `notebooks/colab_runner.ipynb` into the open notebook, and run them in order.
4. Start each job of more than a few minutes in the background with `nohup`. Write its log to Drive.
5. Read the log later with a short cell.
6. While a job runs, run a short check cell at least every 30 minutes (decision D14). Colab can stop an idle runtime.
7. Copy each result file from Drive into `results/` in git. Copy the saved values only.

- The owner does only the steps that the AI cannot do. These steps are to open a notebook, pick the GPU, allow the Drive mount, and read the compute units.
- A fix in a Colab cell goes into `notebooks/colab_runner.ipynb` too. Keep the two the same.
- If the Colab tools are missing, check the server status first.
- If the server failed with a timeout, the owner runs its `uvx` command once in a terminal. Then the owner presses Reconnect in `/mcp`.
- After the work, tell the owner to stop the runtime. An open GPU runtime uses compute units.
- The Drive folder is `MyDrive/driver-distraction`, with `data/raw/statefarm/`, `manifests/`, `logs/`, `runs/`, and `results/`.
- The notebooks of decision D53 run from its folder `notebooks/` and write to `runs_notebook/`. On the laptop, the folder is `G:/My Drive/driver-distraction`.
