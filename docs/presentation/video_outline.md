# Presentation video: outline

> This outline is old. The current script is the Claude Doc of the team, and the edit material is in the Drive folder `video_kit` (decisions D49 to D52).
> The files `script.md` and the reference slides are not in git.

Outline of 2026-12-15 for the video of the final project. The video lasts 8 minutes at most.
The owner plans the content with this file. `docs/presentation/script.md` gives the narration of each part.
The owner records the narration. A friend of the owner makes the final video from the narration, the script, and the reference slides (decision D42).
Each number comes from the result file that its line names. `docs/report/draft.md` gives the context of each number.
The video goes to the lecturer only (decision D40). The lecturer puts the experiments first and wants the pipeline of the application (decision D41).

## Rules for the video

- Use only numbers that a result file holds. The results of the user test stay TBD until the sessions run.
- Do not score the test drivers again for the video. The demo plays the saved demo videos (decision D23).
- The video can show StateFarm images, because it goes to the lecturer only (decision D40). Do not upload it to a public page.
- The persons in the own recording agreed to its use in the report and the user test (decision D34). Tell them that the video uses it too.
- Record in a parked car only.
- Say each score with its meaning, for example "accuracy on 8 new drivers". Show the exact value and its source file on the screen.

## Rules for the editor

The content is fixed. The form is free (decision D42).

- Each item under "Must show" in the script appears in the video. The order of the parts can change only with the agreement of the owner.
- The slides are a reference only. The editor can change the design, the motion, and the layout.
- The editor does not change a number or a claim. A change of the content goes back to the owner.
- The demo can become a showreel with cuts, zoom, and motion. It uses real screen recordings of the running application.
- The demo does not show a state that the application did not give, for example a made-up alert or score. A mockup is not a working application (guideline section 16).
- A chart can move, but its values stay the values of the result files.

## Time plan

Parts 4 and 5 hold the experiments and their results: 3 of the 8 minutes. Parts 6 and 7 hold the application.

| Part | Time | Length | Main message |
|---|---|---|---|
| 1. Problem and user. | 0:00 to 0:25. | 25 s. | A side camera can find a distracted driver for a fleet supervisor. |
| 2. Data and split. | 0:25 to 1:05. | 40 s. | Each score is on drivers that the model did not see. |
| 3. Model and replication. | 1:05 to 1:50. | 45 s. | The project matched the paper first, then trained a smaller transformer. |
| 4. Experiments. | 1:50 to 4:00. | 130 s. | Pretrained weights and more drivers matter most. |
| 5. Test results and errors. | 4:00 to 4:50. | 50 s. | The status is reliable. Talking to a passenger is the weak class. |
| 6. Pipeline of the application. | 4:50 to 5:40. | 50 s. | One frame goes through the same steps as in the evaluation. |
| 7. Demo of the fleet monitor. | 5:40 to 6:40. | 60 s. | The supervisor sees alerts, handles them, and reads the trip report. |
| 8. Real-world fit and limits. | 6:40 to 7:10. | 30 s. | The model fits the StateFarm conditions. Many real conditions are not measured. |
| 9. AI use and close. | 7:10 to 7:40. | 30 s. | The AI wrote much of the work. Tests and result files checked it. |
| Reserve. | 7:40 to 8:00. | 20 s. | Titles, transitions, and pauses. |

## Part 1: problem and user (0:00 to 0:25)

Say:

- Road traffic crashes kill about 1.16 million people each year. A phone gives about 4 times the crash risk (World Health Organization 2026).
- The target user is a fleet supervisor, for example of a bus operator or a logistics company (decision D27).
- The task: one side camera gives one of 10 classes, live, on a laptop. The system must work for new persons.

Show: a title card, 3 seconds of the fleet monitor wall as a hook, and the list of the 10 classes.

## Part 2: data and split (0:25 to 1:05)

Say:

- StateFarm from Kaggle: 22,424 images of 26 drivers in 10 classes (`results/data_audit/statefarm.json`).
- The split is by driver, before all other data work. A random split puts one person in training and in the test.
- 8 test drivers are locked. 18 development drivers form 3 folds of 12 training and 6 validation drivers.
- A test lock in the code refuses the test drivers without a reason. Each opening adds a row to `results/test_access_log.csv`.

Show: `results/figures/data_drivers.png` and a split diagram (section 2.6 of the draft).

## Part 3: model and replication (1:05 to 1:50)

Say:

- Step one replicates the standard ViT of the ViT-DD paper, run R1.
- R1 reaches an accuracy of 89.46 on the 8 test drivers. The paper gives 90.36, and the gate asks 85.36 (`results/replication/scores.md`).
- The final model is DeiT-III Small, a vision transformer. Self-attention joins the hands, the face, and the wheel in one step.
- The model starts from ImageNet-1k weights. A new head gives 10 outputs, and all layers train.

Show: the architecture diagram `data/report/arsitektur.png`. Show the recipe as a table on the screen: AdamW, learning rate 0.0003, label smoothing 0.1, and 20 epochs.

## Part 4: experiments (1:50 to 4:00)

This part has the most time, because the lecturer puts the experiments first (decision D41).
Each step gives the question, the values, the result, and the meaning.

### 4a. Method (1:50 to 2:05)

- Each experiment changes one variable and runs on the 3 folds.
- The score is the mean validation macro F1 of the last epoch (decision P12). Each class has the same weight in it.
- No experiment reads the test drivers. The baseline B0 is the R1 recipe on the folds, with a macro F1 of 88.16 (`results/development/b0_folds.json`).

Show: a table of E1 to E5 with the question and the variable of each (section 5.3 of the draft).

### 4b. E1, architecture (2:05 to 2:30)

Question: which model size fits live use? Source: `results/development/e1.md`.

| Model | Macro F1 | CPU frames per second |
|---|---|---|
| MobileNetV3-Large. | 79.21. | 43.51. |
| EfficientNet-B0. | 75.72. | 35.52. |
| ResNet-50. | 84.46. | 17.73. |
| DeiT-III Small. | 88.34. | 18.52. |
| DeiT-III Base. | 88.27. | 5.89. |

- The two transformers score highest. DeiT-III Small equals DeiT-III Base with a quarter of the parameters.
- DeiT-III Small is about 3 times faster on the laptop CPU. The small CNN models are faster but much less accurate.

Show: `results/figures/e1_tradeoff.png`.

### 4c. E2, start weights (2:30 to 2:50)

Question: does pretraining help on new drivers? Source: `results/development/e2.md`.

- With random weights, DeiT-III Small does not learn. Its macro F1 is 8.85, and its training accuracy stays at 22.83 or less.
- With random weights, MobileNetV3-Large learns the training images, to 97.39 or more. But its macro F1 falls by 38.34 points, to 40.87.
- Meaning: with 18 development drivers, ImageNet weights are necessary. Thus the project uses transfer learning.

### 4d. E3, augmentation (2:50 to 3:10)

Question: does augmentation help, and does the flip hurt? Source: `results/development/e3.md`.

- No augmentation: 81.77. The paper set: 88.34. The paper set with no flip: 89.39.
- With no augmentation, the training accuracy is 100.00, and the gap to new drivers is larger.
- No flip is 1.04 points higher, but the gain is not in each fold: +0.58, -0.80, and +3.35 points.
- Trade-off: no flip misses more distracted images on the folds, 637 against 438 (`results/development/e3_errors.md`).

### 4e. E4, learning rate (3:10 to 3:25)

Question: how sensitive is training to the learning rate? Source: `results/development/e4.md`.

- 0.0001: 86.80. 0.0003: 89.39. 0.0009: 84.45.
- All three fit the training images to 99.92 or more. Thus the learning rate changes the score on new drivers, not the fit.

### 4f. E5, number of training drivers (3:25 to 3:45)

Question: how many drivers does training need? Source: `results/development/e5.md`.

- 4 drivers: 76.57. 8 drivers: 86.03. 12 drivers: 89.39.
- Each added driver helps less, but the score does not reach a limit at 12 drivers. Thus more drivers can raise the score.
- Limit: each run has 20 epochs, so fewer drivers also give fewer training steps.

Show: `results/figures/e5_drivers.png`.

### 4g. Fit and selection (3:45 to 4:00)

- Each run with ImageNet weights reaches a training accuracy of 99.92 or more. The gap is a gap to new drivers, not a classic overfit (`results/development/b0_fit.md`).
- The selection rule has two models. `best` has the highest mean macro F1. `live` has the highest among the models with 5 frames per second or more.
- DeiT-III Small with the paper set and no flip is both (decision D19). It has the highest mean macro F1 and reaches the speed target.

Show: `results/figures/final_recipe_curves.png` and `results/figures/scenarios.png` as a summary of all runs.

## Part 5: test results and errors (4:00 to 4:50)

Say:

- The test lock opened one time, after the selection of the model.
- Final model on the 8 test drivers: accuracy 91.97, macro F1 91.30, and status F1 97.78 (`results/final/scores.md`).
- The test accuracy is above the 89.46 of R1. But the bootstrap intervals overlap: 88.07 to 95.14 against 86.79 to 92.38 (`results/final/bootstrap.json`).
- The drivers differ: p050 has an accuracy of 79.87, and p041 has 97.02 (`results/final/scores.md`).
- The largest error: 134 test images of talking to a passenger get the prediction "safe driving".
- 210 test images get the wrong class "hair and makeup", a class with a hand near the face.
- Brightness, contrast, blur, and noise change the macro F1 by 1.66 points or less. A gray square over 30 percent gives 47.24 (`results/final/robustness.md`).

Show: the test half of `results/figures/confusion.png`, `results/figures/status_errors.png`, and `results/figures/robustness.png`.

## Part 6: pipeline of the application (4:50 to 5:40)

Source: `app/fleet.py`, `ddd/live.py`, `ddd/data.py`, and section 4.2 of the draft.
Say the steps of one frame, from the input to the output:

1. Input: a camera number, a video file, an image, or a stream. Each source gives one frame every 0.5 seconds by default.
2. OpenCV reads the frame in BGR order. The app turns it to RGB.
3. For a car with the wheel on the right, the option `--mirror` flips the frame (decision D21).
4. Preprocessing: resize the short side to 224 pixels with bicubic interpolation, cut the center square of 224 by 224, and normalize with the ImageNet mean.
5. These are the steps of the evaluation. A test checks that the application and the evaluation give the same input.
6. The model runs on the frames of all drivers as one batch. A softmax gives 10 class scores.
7. After a flip, the app swaps the scores of the left-hand and the right-hand classes.
8. Smoothing: the mean scores of the last 5 frames give the class (decision P18).
9. Class `c0` gives the status "safe". The other classes give "distracted".
10. If "distracted" lasts 2.0 seconds, an alert opens, and the app saves the frame.
11. Output: the web page on 127.0.0.1 and one log row for each frame. The log gives the trip report and `alerts.csv`.

Say also: the model is `last.pt` of the final run, trained on Colab. It processes 16.30 frames per second on the laptop CPU and 62.59 on the GPU (`results/final/cost.md`).

Show: a pipeline diagram with the 11 steps. The diagram of section 4.1 of the draft gives the base.

## Part 7: demo of the fleet monitor (5:40 to 6:40)

Record the screen of `app/fleet.py` with the 8 test drivers and the own recording. Show these steps in order:

1. The video wall with 9 tiles: the image, the status, the class, and its score. A demo tile also shows the true class.
2. A tile turns orange. After 2.0 seconds, it turns red, and an alert opens.
3. Press "Mark handled". The response time goes to `alerts.csv`.
4. Click a tile. The detail page shows the 10 class scores live.
5. Open the trip report: a timeline of the classes and each alert with its frame.
6. Press "Model info". The panel shows the model in use and all experiments, from the files in `results/`.

Say: one wrong prediction on the wall, for example talking to a passenger with the status "safe". The own recording has no score (decision D26).

## Part 8: real-world fit and limits (6:40 to 7:10)

Say:

- User test: 5 persons or more act as fleet supervisors and do 7 tasks (decisions D29 to D31). Results: TBD, from the form and `alerts.csv`.
- Fit: the status is more reliable than the class, and a laptop CPU is enough for one camera.
- Limits: 26 drivers acted in daylight, in cars with the wheel on the left. The mirror, the night, and infrared are not measured.
- The 5 frames and the 2.0 seconds are first values with no data. The application is a demonstration, not a safety system.

## Part 9: AI use and close (7:10 to 7:40)

Say:

- Claude Code wrote much of the code, ran the Colab jobs, and drafted the report. The AI use type of the course is "Integrated".
- Checks: the tests, the test lock with its log, and `scripts/check_numbers.py` for each number of the report.
- An error that the checks found: the first R1 run gave the position embedding no weight decay (`docs/AI_LOG.md`).
- The team made the main decisions: the split (D8), the model (D19), and the application (D27). Reflection: `OWNER`.
- Close: the model fits the StateFarm conditions as a demonstration. Next steps: more drivers, cars with the wheel on the right, and a face crop input.

## If the video is too long

Do not cut part 4. Cut in this order:

1. The changed images of part 5.
2. The bootstrap line of part 5.
3. The self-attention line of part 3.
4. Step 5 of part 6.

## Material for the edit

| Material | Place | In git | Note |
|---|---|---|---|
| Report figures. | `results/figures/*.png`. | Yes. | `scripts/plot_figures.py` draws them from the result files. |
| Architecture diagram. | `data/report/arsitektur.png`. | No. | It holds no dataset image. |
| Screenshots of the fleet monitor. | `data/report/fleet_wall.png`, `fleet_detail.png`, and `fleet_model.png`. | No. | They hold StateFarm images. |
| Progress deck. | Private Claude artifact "Progress report: driver distraction detection". | No. | Only the owner can open it. |
| Demo videos. | `data/demo/`. | No. | They hold StateFarm images. |
| Own recording. | `data/own/rec_20261125T155330_realtime.mp4`. | No. | It holds persons. See the rules above. |

## Open choices for the owner

- The speaker of each part.
- The narration is in Indonesian, as the report is (decision P26). The owner can change it.
