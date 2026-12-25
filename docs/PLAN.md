# Plan: driver distraction detection

Written on 2026-11-14 by Claude (Fable 5.2) in the planning session. The owner reviews it.
Sources: `docs/starter/BRIEF.md`, `docs/starter/guideline.docx`, and `docs/LITERATURE.md`.
Each result in this plan comes from a result file in `results/`. Each open number is `TBD`.

## 1. Goal

Build and evaluate a deep learning system that detects driver distraction with an RGB camera, live.
The course is COMP6826001 Deep Learning. The guideline is the authority on the deliverables.

The two deliverables are:

- A working application that reads a camera or a video and shows the result to the user.
- A technical report with the 10 sections of the guideline.

The research questions are:

- RQ1: Does the public ViT-DD recipe reach its reported accuracy on drivers that the model did not see?
- RQ2: How much accuracy does a small model lose, and how much speed does it gain on a laptop?
- RQ3: Which training choices change the accuracy on new drivers?
- RQ4: How does the model behave on own recordings and on changed images?
- RQ5: Is the best model of the test also the right model for the live application?

## 2. Decisions

### 2.1 Decisions of the owner

| ID | Date | Decision | Reason |
|---|---|---|---|
| D1 | 2026-11-13 | DMD is rejected as the main dataset. | The public release has 14 drivers. The owner says that this is too few. |
| D2 | 2026-11-13 | The dataset must have a small size. The system must run live. | Rule of the owner. |
| D3 | 2026-11-13 | The replication passes at 5 points or less below the paper score. | Choice of the owner among 4 options. |
| D4 | 2026-11-13 | The deadline is 3 to 4 weeks after 2026-11-13. The exact date is TBD. | Answer of the owner. |
| D5 | 2026-11-14 | The project starts on StateFarm. The owner requests AUC v2 on the same day. | Choice of the owner among 4 options. |
| D6 | 2026-11-14 | AUC v2 is the test on a second dataset. Void after D7. | Part of D5. |
| D7 | 2026-11-15 | AUC v2 is cancelled. The experiments use StateFarm only. | Choice of the owner. |
| D8 | 2026-11-15 | The development folds come from split v2. Split v1 is void for development. | Choice of the owner among 3 options. The owner approved the file on the same day. Section 4 gives the reason. |
| D9 | 2026-11-15 | The replication runs R1 only. R2 and the emotion experiment E6 are void. | Choice of the owner among 3 options. The face crops and emotion labels of ViT-DD do not download. |
| D10 | 2026-11-15 | R1 uses the ViT-DD config with no face input and no emotion head. | Choice of the owner among 3 options. The paper gives no recipe for R1. See `results/vitdd_recipe_check.md`. |
| D11 | 2026-11-15 | R1 steps the scheduler after each epoch, as ViT-DD does with Lightning 1.7.7. Config key `sched_after_epoch`. | Choice of the owner. The first code stepped it at the start of each epoch. See `results/vitdd_recipe_check.md`. |
| D12 | 2026-11-15 | R1 gives the position embedding the weight decay 0.1, as `ViTDDLM` does. Config key `wd_skip_list`. | Choice of the owner. The first R1 run gave it no weight decay. The owner stopped that run after epoch 10. |
| D13 | 2026-11-15 | The training runs of Phase 2 use the Colab L4, one run at a time. | Choice of the owner among 3 options. All runs have the same GPU and batch size, so their training times compare. |
| D14 | 2026-11-15 | While a training job runs on Colab, the AI runs a short check cell at least every 30 minutes. | Choice of the owner. The runtime of `b0_f1` stopped after epoch 10 with no error in the logs. Colab can stop an idle runtime. |
| D15 | 2026-11-16 | E2 uses DeiT-III Small. | Choice of the owner among 2 options. It has the highest E1 macro F1 and is the live candidate. See `results/development/e1.md`. |
| D16 | 2026-11-16 | E3 uses DeiT-III Small. | Choice of the owner among 2 options. The plan named no model for E3. |
| D17 | 2026-11-16 | E3 has no value with more gray images. | Choice of the owner among 2 options. B0 lost 3.58 points of macro F1 on gray validation images. |
| D18 | 2026-11-16 | E2 adds MobileNetV3-Large with random weights. Its ImageNet value is the E1 run. | Choice of the owner among 2 options. DeiT-III Small with random weights did not learn. See `results/development/e2_checks.md`. |
| D19 | 2026-11-17 | `best` and `live` are one model: DeiT-III Small with the paper set and no flip, `configs/e3_deit3_small_noflip.json`. | Approval of the owner after E4. It has the highest mean macro F1, 89.39, and reaches P8. Its lower status recall is in `results/development/e3_errors.md`. |
| D20 | 2026-11-17 | Step 5 of section 9, the changed test images, is part of the final evaluation. | Choice of the owner among 2 options. Section 9 lists step 5 in the final evaluation. No design choice uses its scores. |
| D21 | 2026-11-17 | In a right-hand-drive car, the app flips each frame left to right. Then it swaps the scores of `c1` and `c3`, and of `c2` and `c4`. | Choice of the owner among 3 options. StateFarm cars have the wheel on the left. The final model trained with no flip. |
| D22 | 2026-11-17 | A phone is the camera. For the live test, the phone is a webcam of the laptop. | Choice of the owner among 3 options. |
| D23 | 2026-11-19 | The demo of the application can show the 8 test drivers with the final model. The demo is not a result for the report. | Choice of the owner among 3 options. The final model trained on all development drivers. The final scores were complete before this demo. |
| D24 | 2026-11-24 | The lecturer approved the topic. The deadline is about the second or third week of December 2026. The exact date is TBD. | Answer of the owner. |
| D25 | 2026-11-30 | The own recordings are one continuous recording. It covers the 10 classes. There are no short clips. | Statement of the owner. |
| D26 | 2026-11-30 | The own recording shows the use of the application in a real car. The report gives no score of it. RQ4 then uses the changed images only. | Statement of the owner. |
| D27 | 2026-11-30 | The application is a fleet monitor with a trip report. The target user is a fleet supervisor. See `docs/APP_OPTIONS.md`. | Choice of the owner among 5 options. The screen is a local web page with no new library. |
| D28 | 2026-12-02 | The progress deck for the lecturer can show screenshots of the fleet monitor. They show StateFarm images and the own recording. The deck stays private and goes to the lecturer only. | Choice of the owner among 3 options. It is an exception to the rule on dataset images in public material. Each person in the own recording must agree. |
| D29 | 2026-12-03 | The user test uses the fleet monitor on the demo videos. Each person acts as a fleet supervisor, not as a driver in a car. | Choice of the owner among 2 options. It fits decision D27 and the plan of the owner of 2026-11-24. `docs/recording/user_test.md` holds the forms. |
| D30 | 2026-12-03 | Persons who act as a fleet supervisor are allowed in the user test. The test has 5 persons or more. | Statement of the owner. It answers the point of guideline section 17. |
| D31 | 2026-12-03 | The persons fill in the consent and the question form as a Google Form in Indonesian. The tester keeps the task form on paper. | Choice of the owner among 3 languages and 2 scopes. `docs/recording/user_test_form.gs` builds the form. |
| D32 | 2026-12-03 | The final report is in Indonesian. The team writes and edits it as a Google Doc. | Choice of the owner among 2 languages and 3 formats. `docs/report/draft.md` stays the English source. |
| D33 | 2026-12-03 | The report can show screenshots of the fleet monitor with the StateFarm images of the 8 test drivers. | Choice of the owner among 3 options. The report stays private and goes to the lecturer only, as in decision D28. |
| D33, part 2 | 2026-12-03 | The screenshots stay out of git, in `data/report/`. They show no own recording. | The own recording needs the agreement of each person in it. |
| D34 | 2026-12-03 | The persons in the own recording agreed. The report screenshots and the user test show 9 drivers: the 8 test drivers and the own recording. | Statement of the owner. It replaces part 2 of D33 for the own recording. |
| D35 | 2026-12-03 | The report has 30 pages at most. The owner wants a Word version written as the final report. | Statement of the owner: the lecturer gives the page limit. |
| D36 | 2026-12-05 | The owner wants to try style B for the Word report: a single-column paper in the IEEE manner. Paragraphs start with no bold run-in heading. | Choice of the owner among 3 template options, after a review of the 26-page version. The owner finds that run-in headings look like AI output. |
| D37 | 2026-12-05 | The report shows its numbers mainly in tables and charts. The text explains them. | Statement of the owner: chapter 7 had too much text with numbers. |
| D38 | 2026-12-05 | The whole report uses style B with tables and charts, as in the sample of chapter 7. | Statement of the owner after the sample. |
| D39 | 2026-12-05 | A sequence in the report is a numbered list. Other points that fit a list are a list too, in place of long paragraphs. | Statement of the owner after version 2 of the Word file. |
| D40 | 2026-12-15 | The presentation video goes to the lecturer only. It can show StateFarm images and the own recording, as the deck of D28 does. | Choice of the owner among 2 options. A public video breaks the StateFarm rules. |
| D41 | 2026-12-15 | The video puts the experiments first. It also explains the pipeline of the application, from the input through the preprocessing to the output. | Statement of the owner: the wish of the lecturer. See `docs/presentation/video_outline.md`. |
| D42 | 2026-12-15 | This session writes the script and reference slides in HTML. The owner records the narration. A friend makes the final video. | Statement of the owner. The content is fixed, and the design, the motion, and the demo edit are free. |
| D42, part 2 | 2026-12-15 | The demo can become a showreel of real screen recordings of the application. | Statement of the owner. The outline adds that the showreel shows no state that the application did not give. |
| D43 | 2026-12-15 | The fleet monitor opens on a guide in the style of an aircraft manual. A page "Try the model" scores a camera or a photo. | Choice of the owner among 3 options: camera and photo, camera only, or photo only. The guide uses the rules of ASD-STE100. |
| D43, part 2 | 2026-12-15 | The guide and the page "Try the model" have English and Indonesian text, with a switch. The monitor stays in English. | Choice of the owner among 3 options. The guide gives the English names of the buttons of the monitor. |
| D43, part 3 | 2026-12-15 | The first trip starts with the button "Start", not with the start of the server. | Choice of the owner among 2 options. No alert opens while a person reads the guide, so `alerts.csv` stays correct. |
| D43, part 4 | 2026-12-15 | The guide and the page "Try the model" came from person 2 of the user test. | Statement of the owner. Persons 1 and 2 used the monitor without the guide. |
| D44 | 2026-12-15 | Each person of the user test reads the guide before the tasks. The guide is in Indonesian, with no time limit. | Statement of the owner. The person does not use the page "Try the model", because no camera records the person. |
| D45 | 2026-12-15 | The report gives the user test results of all persons together. It does not name the change after person 2. | Statement of the owner: the change gives more varied feedback. The report makes no claim that each person read the guide. |
| D46 | 2026-12-15 | The guide page becomes a tour of 6 steps on the monitor, with Next, Back, and Skip. | Choice of the owner among 2 forms. The owner found the long guide too tiring to read. |
| D46, part 2 | 2026-12-15 | At each step, a dark layer leaves one real part of the monitor visible. The card explains that part. | The owner selected this form over cards with small pictures. |
| D46, part 3 | 2026-12-15 | The tour covers only the use of the monitor, not the work of the model. `app/guide.html` is deleted. | Statement of the owner, and a choice among 2 options. |
| D46, part 4 | 2026-12-15 | The tour opens on each open of the monitor before the first trip. The button "?" opens it again. | Choice of the owner among 2 options. The server starts again for each person of the user test. |
| D46, part 5 | 2026-12-15 | The last step of the tour starts the first trip. Decision D44 now applies to the tour. | The tour replaces the guide of decisions D43 and D44. |
| D47 | 2026-12-19 | Part 3 of the video opens with a short look at the 5 models: the two families, CNN and transformer, and one sentence for each model. | Choice of the owner among 3 places. The model names then do not come as a surprise in the experiments. |
| D47, part 2 | 2026-12-19 | The video does not show the user test. Its results stay in the report. The time goes to the look at the models. | Statement of the owner. The new time plan is in the Claude Doc of the script. |
| D48 | 2026-12-19 | The video does not show the use of AI. Part 8 holds the conclusion, the limits, and the closing words. | Statement of the owner. The report keeps section 10 on the use of AI. |
| D49 | 2026-12-20 | The editor of the video gets a folder `video_kit` on Drive with the finished material only: the script, the figures, the app recordings, the diagram, and the Colab logs. | Choice of the owner among 2 options. The raw StateFarm images, the checkpoints, and personal data stay out. |
| D49, part 2 | 2026-12-20 | The owner records the screen of the app for the demo. The HTML slides are not needed. | Statement of the owner. The laptop of the owner has the final model and the demo videos. |
| D50 | 2026-12-20 | The speakers can change the words of the narration a little. The numbers and the claims stay. The editor selects the software, the music, and the sound effects. | Statement of the owner. Each person speaks in a different way. |
| D50, part 2 | 2026-12-20 | Each speaker records a video and the voice to `video_kit/06_pembicara/`. The faces show a few times where they do not disturb. The video has subtitles. | Statement of the owner. |
| D50, part 3 | 2026-12-20 | Section 5 of the narration drops the test on changed images. A video a little longer than 8 minutes is acceptable. | Statement of the owner. The new total is 8:35 at 130 words per minute. |
| D50, part 4 | 2026-12-20 | The preprocessing picture uses one frame of the own recording, not a StateFarm image. The covers give the names and student numbers of the report. | Statement of the owner. The frame is 1280 x 720, so the resize gives 398 x 224 before the center crop. |
| D51 | 2026-12-20 | The AI records the demo with a script: one clip for each feature, with still holds around each action. The editor fits the clips to the voice with freeze frames, slow motion, and cuts. | The owner asked for a video that follows the speaker. Clips with holds are easy to stop at any point. This replaces part 2 of decision D49. |
| D51, part 2 | 2026-12-20 | The clips show real model errors, and `DAFTAR_KLIP.txt` marks them. The editor does not show an error as a correct detection. | The rule of decision D42, part 2: the video shows no state that the application did not give. |
| D52 | 2026-12-20 | The prompt for the editor gives rules on the content only. The concept, the style, the motion, and the form of each part are free. | Statement of the owner: the editor works as a professional motion designer. The real charts, the numbers, and the true app states stay. |
| D52, part 2 | 2026-12-20 | The narration names the ViT-DD paper and does not use the word "acuan" for it. | The owner found the word "acuan" rare in speech. The name of the paper is clear to the lecturer. |
| D53 | 2026-12-22 | All 44 training runs run again inside Python notebooks. Each notebook holds its own code, its output, and short notes. | The lecturer wants the code and its output together in one notebook. Choice of the owner among 3 scopes. See section 17. |
| D54 | 2026-12-22 | The report takes the numbers of the new notebooks. The finished video keeps the old numbers, and the report says so in one sentence. | Choice of the owner among 3 options. The lecturer then finds each number of the report in a notebook. |
| D55 | 2026-12-22 | The notebooks score the 8 test drivers again: one time for R1 and one time for the final model. | Choice of the owner among 2 options. No design choice reads these scores. The access log gets a row for each time. |
| D56 | 2026-12-22 | The notebooks for the lecturer can show StateFarm images. The versions on GitHub have no StateFarm image. | Choice of the owner among 2 options. The repository is public. This follows decisions D28, D33, and D40. |
| D57 | 2026-12-22 | Three configs also run with the seeds 43 and 44: DeiT-III Small with the flip, the same model with no flip, and DeiT-III Base. | Choice of the owner among 3 options. The first runs gave small differences here: 0.07 and 1.04 points. This adds 18 runs. |
| D58 | 2026-12-22 | The deadline is in January 2027. The owner has 703 compute units. | Statement of the owner. All runs fit. |
| D59 | 2026-12-22 | The code of the notebooks is easy to read, and each cell has one clear job. | Statement of the owner. |
| D60 | 2026-12-22 | The notebooks and their charts keep the common machine learning terms in English, as the video script does. The tone is not stiff. | Statement of the owner. Examples: driver, class, training, validation, testing, pretrained weights, and "konfigurasi" in place of "resep". |
| D60, part 2 | 2026-12-22 | The explanations also follow the sentences of the video narration. They use "kami", full sentences, and no bold labels. | The owner wrote the narration in own words. |
| D61 | 2026-12-22 | The speed test stays a script on the laptop of the owner. The notebooks give its result. | Statement of the owner. Notebooks 05 and 11 read the file of the script. Notebook 12 gets the speed of the final model as text after the test. |
| D62 | 2026-12-23 | E4 and E5 run with seed 42 first. If a value is less than 1.76 points of macro F1 from the reference run, it gets the seeds 43 and 44 too. | Choice of the owner among 3 options, before the runs of E4 and E5. Two equal configs with one seed can differ by this much. See `results/notebooks/run_spread.json`. |

The owner also selected 9 distraction classes for DMD on 2026-11-13. This choice is void because of D1.

### 2.2 Decisions of the planning session

The owner can change each of these decisions.

| ID | Decision | Reason |
|---|---|---|
| P1 | The replication target is ViT-DD (Ma and Wang 2022) on StateFarm. | It has the highest score by driver with public code, config files, and split lists. |
| P2 | The model has the 10 classes of the dataset. | The paper uses them. |
| P3 | The product status has two values. Class `c0` is safe. Classes `c1` to `c9` are distracted. | The dataset defines these 9 classes as distraction. |
| P4 | The test drivers are the 8 drivers of the public split list. | This makes the score comparable with the paper. |
| P5 | Development uses 3 folds of the 18 training drivers. | Each training driver is a validation driver one time. |
| P6 | The project has its own training code with `timm` and PyTorch. | The public code needs old library versions. Own code serves all experiments. |
| P7 | The application is a desktop program with an OpenCV window. | It is the smallest program that runs in real time on a laptop. |
| P8 | The live speed target is 5 processed frames per second or more on the laptop. | Smoothing needs some results per second. |
| P9 | The gate reads the last epoch of the run with seed 42. | The public config uses seed 42. No selection on test drivers occurs. |
| P10 | The manifests and the public ViT-DD image lists stay in `data/`, not in git. | They hold the image names of the dataset. |
| P11 | The split file holds the 3 folds with the train and the validation drivers of each fold. | A reader sees each part with no code. A test keeps the lists equal to the output of the split method. |
| P12 | A development run gives the scores of its last epoch on its validation fold. | Phase 3 has no validation part to select an epoch. Decision P9 reads the last epoch too. |
| P13 | Values that section 8.2 does not name come from the R1 config. | Each experiment then changes one variable from B0. |
| P14 | The E1 models start from the default ImageNet-1k weights of `timm` 1.0.31. DeiT-III Base starts from the weight file of R1. | B0 and the DeiT-III Base of E1 then have the same start weights. |
| P15 | The E3 value "None" has no random step. The random crop becomes a center crop, as in the evaluation. | The paper set lists the random crop as a step of the augmentation. See `results/vitdd_recipe_check.md`. |
| P16 | The E3 value with the highest mean validation macro F1 wins E3. The paper set with no flip wins. | Section 8.5 selects models by the same score. See `results/development/e3.md`. |
| P17 | E4 uses the winner of E3: DeiT-III Small with the paper set and no flip. The values are 0.0001, 0.0003, and 0.0009. | The owner waits for E4 before the choice of section 8.5. The value 0.0003 is the run `e3_deit3_small_noflip`. |
| P18 | The first application takes the mean scores of the last 5 frames. It gives the alert after 2.0 seconds of a distracted status. | First values with no data. E8 compares smoothing on own video. The options `--window` and `--alert-seconds` change them. |
| P19 | Each own clip and each action of the continuous recording is about 10 seconds. | First value with no data. The owner can change it. See `docs/recording/GUIDE.md`. |
| P20 | Step 5 of section 9 uses these strengths. Brightness and contrast: factors 0.6, 0.4, and 0.2. Blur: radius 1, 2, and 4 pixels. | Section 9 names the changes but no values. The owner can change them. `ddd/robust.py` holds them. |
| P20, part 2 | Noise: standard deviation 10, 20, and 40 on the 0 to 255 scale. Cover: a gray square on 10, 20, and 30 percent of the image. | Same reason. |
| P21 | E5 uses the final recipe, DeiT-III Small with no flip. A run keeps 4 or 8 of the 12 training drivers of its fold. | The owner asked for E5. The value 12 is the run `e3_deit3_small_noflip`. The validation drivers stay the same. |
| P21, part 2 | The kept drivers are the first after a shuffle with seed 42. Thus the 4 drivers are a part of the 8 drivers. | `driver_subset` in `ddd/splits.py` does this. The epochs stay at 20, so a smaller part gives fewer steps. |
| P22 | The Word report uses a single-column technical report template: A4, margins of 2.5 cm, Times New Roman 11 pt, and line spacing 1.15. | The guideline asks for 10 sections, and decision D35 allows 30 pages. The owner asked the AI to select a template. |
| P22, part 2 | It has a cover, an abstract, a contents, numbered captions, tables with three rules, and author-year citations. | Wide tables and screenshots need one column. A two-column paper template leaves little room for them. |
| P23 | Style B has a title block and the abstract on page 1, and the contents on page 2. Chapter headings are centered in small caps. Body paragraphs have a first-line indent of 0.75 cm. | The guideline fixes the 10 chapters but not the format. The IEEE template centers its chapter headings. |
| P23, part 2 | Each chapter has 2 to 4 sections, about 28 in place of 63. A paragraph starts with a topic sentence that names its item of the guideline. | The 26-page version had 28 sections of fewer than 80 words. It gave the research questions, the users, and the limits 2 to 4 times. |
| P23, part 3 | Foreign terms are in italics, for example *fold* and *epoch*. Names of datasets, models, and products are not. | The spelling rules of Indonesian (EYD) set italics for foreign terms. The review of the 26-page version listed the missing italics. |
| P24 | Chapter 7 refers to the tables and figures of chapter 6 and gives few numbers in its text. It adds a check table, a summary table, and two charts. | Chapter 6 holds the values. `scripts/plot_figures.py` draws the charts from the result files, so no value is typed by hand. |
| P24, part 2 | The chart of the changed test images replaces their table. The chart of E5 leaves the report, because the chart of all runs shows E5. | The text has fewer numbers but the same facts. The values stay in `results/final/robustness.md` and `results/development/e5.md`. |
| P25 | The video outline gives the experiments and their results 3 of the 8 minutes, and the application about 2 minutes. 20 seconds stay in reserve. | The guideline gives no rule for the video. Decision D41 puts the experiments first. See `docs/presentation/video_outline.md`. |
| P26 | The narration of the video is in Indonesian. | The report is in Indonesian (decision D32). The owner did not select a language. The owner can change it. |
| P27 | The page "Try the model" saves no image and writes no log. Its images go only to the server on the same laptop. | Own recordings need the consent of each person. A trial has no consent form. |
| P28 | In the user test, the person can leave the sound off. Then the tester turns it on, and this click is not help. | The tour asks the person to turn on the sound. The old plan turned it on for each person, so the sound stays the same. |
| P29 | The test comparison of the final model and R1 uses a paired bootstrap of the difference over the 8 test drivers. The separate intervals stay too. | Both models have the same test drivers. The owner asked for the paired view. `scripts/bootstrap_drivers.py` reads saved tables only, so the test lock stays closed. |
| P30 | The work has 12 notebooks and a pilot: one for the data and eleven for the training. The longest one needs about 6 hours. | All 62 runs need about 30 hours on the L4. The Colab FAQ gives 12 hours at most for one notebook. |
| P31 | The notebooks use the deterministic mode of PyTorch. A second run on the same GPU type then gives the same numbers. | On the L4, the same calculation gave a different loss in each run. On the laptop, DeiT-III Small, EfficientNet-B0, and ResNet-50 repeat exactly in this mode. |
| P31, part 2 | MobileNetV3-Large does not repeat exactly on the laptop, also in this mode. On the L4, the pilot repeated all 5 models exactly. | The pilot of 2026-12-22 trained each model 30 steps, two times in one session. |
| P32 | The final model stays the model of D19. A new order of the models in the new runs does not change it. The report gives the new order as it is. | DeiT-III Small and Base differ by 0.07 points of macro F1 only. The choice comes before the new runs, so the new scores cannot steer it. |
| P33 | No run repeats because of its score. If a session stops, the whole notebook runs again from the top, and the AI log names it. | Each notebook then shows one complete execution. |
| P34 | Two models that differ by less than the spread between the seeds count as equal. Then the smaller and faster model wins. | This rule comes before the new runs. It gives the same reason for each close comparison. |
| P35 | The training runs inside its cell, not in the background. The check cell of D14 is not necessary, and it cannot run. | Colab runs one cell at a time, and a cell that runs keeps the notebook busy. The AI reads `history.csv` on Drive. |
| P36 | The seeds 43 and 44 of E5 keep the 8 drivers of P21. Only the seed of the training changes. | The limit of D62 comes from runs with equal images. A new choice of drivers changes a second thing in the same run. |

## 3. Data

### 3.1 StateFarm (first dataset)

- 22,424 labeled images of 26 drivers. The size is 640 by 480 pixels, RGB.
- One camera at the side of the driver. A truck pulled the car during the recording.
- The file `driver_imgs_list.csv` gives the driver and the class of each image.
- The competition has more images with no label. This project does not use them.
- Access: Kaggle account and the competition rules.
- The rules limit the data to the competition. The owner asks the lecturer about this point.

### 3.2 AUC v2 (cancelled)

- Decision D7 cancels AUC v2. No part of this plan uses it.

### 3.3 Own recordings (third data source)

- Purpose: evaluation in real use and the test of the live application.
- Place: a parked car only. The camera is at the side of the driver, as in the datasets.
- Each person does the 10 classes as short clips. Each person also does one continuous sequence.
- A label file gives the start and the end of each action.
- Each person signs a consent form. The files stay private.
- No person is in two parts of a split.
- `docs/recording/` holds the guide, the consent form, and an example of the label file.
- Decision D25: one continuous recording covers the 10 classes. There are no short clips.
- Decision D26: the own recording is a demonstration of real use. The report gives no score of it.
- `scripts/score_own.py` scores the log of `app/live.py` for a check only. Its output goes to `runs/own_scores/`, not to `results/`.

### 3.4 Classes

The own recordings use these class names. Their labels map to the StateFarm codes by name.

| Name | StateFarm | Status |
|---|---|---|
| Safe driving. | `c0`. | Safe. |
| Texting, right hand. | `c1`. | Distracted. |
| Phone call, right hand. | `c2`. | Distracted. |
| Texting, left hand. | `c3`. | Distracted. |
| Phone call, left hand. | `c4`. | Distracted. |
| Radio. | `c5`. | Distracted. |
| Drinking. | `c6`. | Distracted. |
| Reaching behind. | `c7`. | Distracted. |
| Hair and makeup. | `c8`. | Distracted. |
| Talking to passenger. | `c9`. | Distracted. |

### 3.5 Data preparation

- Audit: count the images of each driver and class. List missing files, image sizes, and exact copies.
- Resize: 224 by 224 pixels for the models of this plan.
- Scale: the mean and the standard deviation of the pretrained weights. These are constants.
- Augmentation: only on training images. Section 8 gives the values.
- Storage: raw files in `data/raw/`. A manifest holds the SHA-256 hash of each file.
- Colab: the data lives on Google Drive. A run copies it to the local disk first.

## 4. Splits and the test lock

- The driver of each image comes from `driver_imgs_list.csv`.
- Test part: drivers p002, p012, p026, p035, p041, p045, p050, p075. It has 6,525 images.
- Development part: the other 18 drivers. It has 15,899 images.
- These two parts are the public lists `val_list_d_01.csv` and `train_list_d_01.csv` of the ViT-DD repository.
- Folds: 3 folds with 6 development drivers each. Decision D8 selects split v2.
- The file `splits/statefarm_v2.json` holds the driver numbers of each part. It holds no image.
- The replication and the final evaluation use the development part and the test part only. The folds do not change them.
- The owner approved `splits/statefarm_v2.json` on 2026-11-15.

Split v1 and split v2 have the same test part. Only the folds are different.

- Split v1: a shuffle with seed 2026 makes the folds.
- A check of split v1 found two scene groups (a car or a camera position) in the drivers. See `results/data_audit/statefarm_split_check.json`.
- In split v1, the validation part of fold 0 holds 5 of the 6 development drivers of the first scene group.
- Split v2: each fold has 2 development drivers of the first scene group and 4 of the second.
- Of these assignments, split v2 takes the one with the smallest range of validation image counts. A full search finds it, with no seed.
- `results/data_audit/statefarm_v2_split_check.json` holds the check of split v2.
- Limit: the test drivers share their scene groups with the development drivers. The test score measures new persons in known cars.

The test lock has these rules:

- Only two points score the test drivers: the replication (section 7) and the final evaluation (section 9).
- The data loader refuses the test part unless a run sets the unlock flag.
- Each unlock writes a row to `results/test_access_log.csv`. The row holds the time, the git commit, and the reason.
- Status on 2026-11-17: the log holds the rows of R1 and of the final test evaluation.
- Decision D20: step 5 of section 9 is part of the final evaluation. Each of its runs adds a row with the reason "Phase 3 step 5".
- Decision D23: the demo videos of the test drivers open the lock one time. Their row has the reason "Phase 4 demo videos".
- The demo of the test drivers gives no score. No smoothing value or alert time changes because of this demo.
- No design choice reads a score of the test drivers.
- The own test persons follow the same lock. Only the final evaluation scores them.

Tests in `tests/` keep these rules:

- No driver is in two parts.
- The test part is equal to the public list.
- The 3 folds divide the development part with no overlap.
- The folds of split v2 are equal to the output of the search.
- The class map gives each StateFarm code one name and one status.

## 5. Metrics and targets

The metrics are fixed before the first run.

- Accuracy: the share of images with the correct class.
- Class-mean accuracy: the mean of the accuracy of each class.
- Macro F1: the mean of the F1 scores of the 10 classes.
- Binary scores: precision, recall, and F1 of the status "distracted".
- Live scores on continuous video: false alarms per minute of safe driving, and the delay of an alert.

The replication targets follow decision D3:

| Run | Paper score | Pass at |
|---|---|---|
| R2. ViT-DD on StateFarm. Void after decision D9. | 92.51. | 87.51 or more. |
| R1. Standard ViT on StateFarm. | 90.36. | 85.36 or more. |

Rules for the gate G1:

- Decision D9: G1 reads R1 only. R2 does not run.
- If R1 passes, G1 passes. The accuracy and the class-mean accuracy must each reach the threshold.
- The reason for two scores: the paper text and the public code define the accuracy differently.
- If a score is less than 1.00 point from its threshold, run seeds 43 and 44 too. Then G1 reads the mean of the 3 seeds.

Other rules:

- Development compares models by the mean macro F1 of the 3 validation folds.
- The final report gives all metrics, the score of each test driver, and a bootstrap interval over drivers.
- The brief names a wish of about 0.70. The thresholds of G1 are above it.

## 6. Phase 0: setup

Tasks of the owner:

- O1. Ask the lecturer about the topic change, the StateFarm rules, the user test method, the exact deadline, and the report language.
- O2. Sign in to Kaggle and accept the rules. Download `imgs.zip` and `driver_imgs_list.csv` to `data/raw/statefarm/`.
- O3. Void after decision D7.
- O4. Review this plan, `docs/LITERATURE.md`, and `docs/AI_LOG.md`.
- O5. Find the persons for the own recordings and for the user test.

Tasks of Claude:

- C1. Start git. Add `data/`, `runs/`, and weight files to `.gitignore`. Make the package `ddd` and the test setup.
- C2. Write the audit script. It writes `results/data_audit/statefarm.json`.
- C3. Write the split file and the tests of section 4.
- C4. Write the manifest script and the Colab notebook.
- C5. Download the public lists, config files, weights, and face crops of ViT-DD. Record what downloads.
- C6. Measure the first run on Colab and on the laptop. Write `results/compute/first_run.json`.
- C6 status on 2026-11-15: the laptop part and the Colab part are in `results/compute/first_run.json`.
- The Colab part is one full epoch of R1 at batch 128 on an NVIDIA L4. The GPU log is `results/compute/c6_colab_gpu.csv`.
- On 2026-11-15, the Colab page gave about 1.94 compute units per hour for the L4 runtime.
- Source: the key `colab_compute_units` of `results/compute/first_run.json`. The owner read the page.
- On the laptop, the R1 config stops with CUDA out of memory at batch 128. R1 runs on Colab only.

Phase 0 is complete after these points:

- All tests pass.
- The audit file exists and the owner read it. The owner read it on 2026-11-15.
- The owner approved the split file.

## 7. Phase 1: replication and gate G1

The recipe comes from the public config `vitdd_sfddd_sbd.yaml`:

- Model: `deit3_base_patch16_224` from `timm`, with ImageNet weights.
- Input: the driver image at 224 pixels. ViT-DD adds a face crop at 32 pixels.
- Trainable parts: each parameter with `.attn.` in its name, the head, and the position embedding.
- Training: 20 epochs, batch size 128, AdamW, weight decay 0.1, learning rate 0.0003.
- Schedule: 5 warm-up epochs from 0.000001, then a cosine curve to 0.
- Other values: no label smoothing, no Mixup, color jitter 0.3, the 3-Augment set, seed 42, 32-bit numbers.
- Decision D10: R1 uses this recipe with no face input and no emotion head.
- ViT-DD loss: weight 0.999 for the driver task and 0.001 for the emotion task.

Steps:

- R0. Score the public ViT-DD weights on the test drivers with the evaluation code of this project. R0 cannot run because the weights do not download.
- R1. Train the standard ViT on the 18 development drivers. Score the last epoch on the test drivers.
- R2. Train ViT-DD with the face crops and emotion labels of the authors. Void after decision D9.
- R1 is the first unlock of the test lock.

Points to check before R1:

- The `timm` name of the model gives different default weights in old and new versions. Use the weights of the 2022 code.
- The paper text gives batch size 256. The public config gives 128. This plan uses the config.
- Read the public data code and list each augmentation step. Find out whether the code flips images. Done in `results/vitdd_recipe_check.md`.
- Record each difference from the recipe in the run folder. Done in `results/replication/r1_vit_s42/recipe_differences.md`.

Outputs in `results/replication/`:

- One metrics file for each run.
- One table with the paper scores and the scores of this project.
- The confusion matrix and the score of each test driver.

Gate G1:

- If G1 passes, start Phase 2.
- If G1 fails, stop. Report the numbers to the owner. The owner decides the next step.

Status of R1 and G1 on 2026-11-15:

- R1 ran on Colab with an NVIDIA L4, at commit `f9c64dd`. The run folder is `runs/r1_vit_s42` on Drive.
- Decisions D11 and D12 changed the training code before the run. A first run stopped after epoch 10. No test driver was scored with it.
- The evaluation scored epoch 19 on the test drivers one time. `results/test_access_log.csv` holds the row of this unlock.
- R1 has the accuracy 89.46 and the class-mean accuracy 89.16. Source: `results/replication/r1_vit_s42_test_metrics.json`.
- Both scores are more than 1.00 point above 85.36. Thus the seeds 43 and 44 do not run.
- G1 passes. Phase 2 starts after a yes of the owner. `results/replication/scores.md` holds the table of scores.

## 8. Phase 2: development

Phase 2 starts only after G1 passes. The runs of Phase 2 train on the 18 development drivers only.

### 8.1 Gaps of the paper

| Gap | Fact | Action in this plan |
|---|---|---|
| 1. | The config has no validation part. It reads the test list as the validation list. | Select with the 3 folds only. |
| 2. | The paper has one split with 8 test drivers and no spread. | Give the score of each driver and a bootstrap interval. |
| 3. | The accuracy definition is not clear. | Report the accuracy and the class-mean accuracy. |
| 4. | The paper names a horizontal flip. Four classes depend on the left or right hand. | Experiment E3. |
| 5. | Each model is scored on its own dataset only. | Test on own recordings. |
| 6. | The paper has no test on video and no smoothing. | Experiment E8 on own continuous video. |
| 7. | The model is large. The paper reports 15.56 frames per second on an NVIDIA 3090 Ti. | Experiment E1 with small models. Measure the speed on the laptop. |
| 8. | ViT-DD needs a face crop for each frame at run time. | Out of scope after decision D9. |
| 9. | The data is staged and has one camera position. | Own recordings and a guide for the camera position. |

### 8.2 Experiments

Each experiment changes one variable. Each value runs on the 3 folds. E8 is the exception.
E8 reads own video of the persons that are not test persons (section 9).
The guideline asks for a baseline and 2 more scenarios. The "Must" rows give a baseline and 3 scenarios.

| ID | Question | Variable | Values | Priority |
|---|---|---|---|---|
| B0 | What is the baseline? | None. | DeiT-III Base with the recipe of section 7. | Must. |
| E1 | Which model size fits live use? | Architecture. | MobileNetV3-Large, EfficientNet-B0, ResNet-50, DeiT-III Small, DeiT-III Base. | Must. |
| E2 | Does pretraining help on new drivers? | Start weights. | Random weights and ImageNet weights, for the best small model of E1. | Must. |
| E3 | Does augmentation help? Does the flip hurt? | Augmentation. | None. The paper set. The paper set with no flip. | Must. |
| E6 | Does the emotion task help? | Second task. | R1 and R2 of Phase 1. No new run. | Void after decision D9. |
| E4 | How sensitive is training to the learning rate? | Learning rate. | The default, one third of it, and 3 times it. | Next. |
| E5 | How many drivers does training need? | Number of train drivers. | 4, 8, and 12 drivers. | Next. Done on 2026-11-20. See `results/development/e5.md`. |
| E8 | Does smoothing help on video? | Smoothing window. | None. A majority vote. A moving mean. | Void after decision D26. |
| E7 | Which layers must train? | Trainable layers. | A linear head only. Attention layers only. All layers. | Last. |

Shared recipe of the development runs:

- ImageNet weights from `timm`. All layers train. B0 and E7 are the exceptions.
- AdamW, 5 warm-up epochs, a cosine curve, 20 epochs, label smoothing 0.1, seed 42.
- Learning rate 0.0003 for the ViT models and 0.001 for the CNN models.
- The augmentation set that wins E3. Before E3, the paper set.
- Decision P13: batch size 128, weight decay 0.1, a warm-up from 0.000001, the scheduler step of D11, no drop path, 32-bit numbers.
- The configs are `configs/b0.json` and `configs/e1_*.json`. The queue file `configs/queue_phase2.txt` gives the order of the runs.
- E2 and E3 change one key of `configs/e1_deit3_small.json` each. Their configs are `configs/e2_*.json` and `configs/e3_*.json`.
- The ImageNet value of E2 and the paper-set value of E3 are the runs of `e1_deit3_small`.
- Decision D18 adds `configs/e2_mobilenetv3_large_random.json`. Its ImageNet value is the runs of `e1_mobilenetv3_large`.
- Decision P17 adds `configs/e4_deit3_small_lr1e-4.json` and `configs/e4_deit3_small_lr9e-4.json`.
- Decision P21 adds `configs/e5_deit3_small_4drivers.json` and `configs/e5_deit3_small_8drivers.json`, with the config key `train_drivers`.
- The config key `init_values` sets the start value of the layer scales of a ViT. Only the checks of `results/development/e2_checks.md` use it.
- `scripts/summarize_folds.py` writes the scores of each fold and their mean to `results/development/`.
- `scripts/score_gray.py` scores the fold runs on gray validation images. It measures the use of color by a model.
- `scripts/score_gray.py` writes the confusion matrix, the scores of each class, and the scores of each driver for section 8.4.
- `scripts/measure_speed.py` measures the processed frames per second for decision P8, on the laptop GPU and CPU.
- For P8, a frame is a 640x480 image through `eval_transform` and the model, one frame at a time. The camera read is not part of it.

### 8.3 Training analysis

Each run writes these values for each epoch: training loss, validation loss, training accuracy, validation accuracy, and validation macro F1.
The training accuracy counts the augmented images during the epoch. The validation loss uses the loss of the training, with its label smoothing.

The analysis covers these points of the guideline:

- Curves: fit too close to the training data, fit too weak, unstable training, and convergence.
- Sensitivity to the learning rate (E4) and to the number of drivers (E5).
- Model comparison: accuracy, macro F1, training time, parameters, file size, and speed.
- The trade-off between accuracy, size, and speed.

### 8.4 Error analysis

- The confusion matrix of the validation folds.
- The F1 score of each class and the accuracy of each driver.
- The largest confusions, with an explanation and example images.
- A search for patterns: left against right hand, safe driving against talking, and drivers with low scores.

### 8.5 Model choice

Phase 2 ends with two models:

- `best`: the model with the highest mean macro F1 on the validation folds.
- `live`: the model with the highest mean macro F1 among the models that reach the speed target P8.

The owner approves the two models before Phase 3.

Status on 2026-11-17: decision D19 selects one model for `best` and `live`. Thus step 1 of Phase 3 is one run.
The config of that run is `configs/final_deit3_small_noflip.json`.
On 2026-11-17, steps 1 and 2 of Phase 3 ran. See `results/final/scores.md`.
On 2026-11-17, steps 5 and 6 ran on the laptop. See `results/final/robustness.md` and `results/final/cost.md`. Step 4 is void after decision D26.
Step 7 needs no run, because decision D19 makes `best` and `live` one model. Report section 8.8 gives the reason.

## 9. Phase 3: final evaluation

This phase is the second unlock of the test lock. It has no model selection.

1. Train `best` and `live` on all 18 development drivers with the selected config.
2. Score them on the 8 test drivers. Give all metrics of section 5.
3. Void after decision D7.
4. Void after decision D26. The own recording is a demonstration with no score.
5. Change the test images and score again: brightness, contrast, blur, noise, and a covered area. Use 3 strengths.
6. Measure the cost: parameters, file size, memory, and speed on the laptop GPU and CPU.
7. Compare `best` and `live`. Say which model fits the application, and why.

Rule for the own recordings:

- With 6 persons or more, half of the persons select the smoothing window. The other half is the test.
- With fewer persons, the smoothing window is fixed before the test. All persons are the test.

Outputs in `results/final/`: the metrics files, the tables, and the figures for the report.

## 10. Phase 4: application and user test

The application does these steps:

1. Read a frame from a camera, a video file, or an image file.
2. Resize and scale the frame in the same way as the evaluation code.
3. Run the `live` model.
4. Smooth the class scores over time.
5. Show the class, the status (safe or distracted), and the class scores on the screen.
6. Give an alert after a continuous distraction of a set length.
7. Write each result to a log file.

Rules for the application:

- A test compares its preparation of a frame with the evaluation code.
- A guide tells the user where to put the camera.
- The application is a demonstration. It is not a safety system for the road.

Status on 2026-11-17: `app/live.py` and `ddd/live.py` do steps 1 to 7. `tests/test_live.py` holds the test of the frame preparation.
`docs/recording/GUIDE.md` is the guide for the camera position and the recordings. The application did not read a camera in a car yet.
`docs/recording/user_test.md` holds the plan and the forms of the user test.
`scripts/make_demo_video.py` makes demo videos of the development drivers, with the true class of each part.
With `--test`, the script makes the videos of the 8 test drivers (decision D23). It opens the test lock one time.
A demo video of a development driver uses the fold model that did not train on that driver. A test driver uses the final model.
`app/live.py --driver` selects a demo video. Each frame stays 0.5 seconds on the screen. The space key pauses the video.
The demo is not a result for the report.
Status on 2026-12-01: `app/fleet.py` is the fleet monitor of decision D27. A local web page in style B shows a video wall.
An open alert needs the button "Mark handled". The session file `alerts.csv` holds the response time of the supervisor.
The trip report of each driver uses `ddd/fleet.py`. `tests/test_fleet.py` holds its test.
Status on 2026-12-15: a tour of 6 steps on `app/fleet.html` shows the main use (decision D46). `app/try.html` is the page "Try the model".
`app/base.css` and `app/base.js` hold the shared style of the 2 pages. `score_image` in `ddd/live.py` scores one image, with a test.

User test (decision D29):

- Each person acts as a fleet supervisor and uses `app/fleet.py` with the demo videos on the laptop. No person sits in a car.
- Each person does a fixed list of tasks. A form records the result of each task.
- A short question form records how easy and how useful the application is.
- The file `alerts.csv` of each trip gives the response time of the person to each alert.
- All answers are real. No answer is made up.
- Decision D30 allows persons who act as a fleet supervisor (guideline section 17). The test has 5 persons or more.
- The persons fill in a Google Form in Indonesian (decision D31). The tester keeps the task form on paper.
- On 2026-12-03, the task form became a Google Docs template in Indonesian, with a filled example. The tester can print a copy.
- Decision D44: each person goes through the tour before the tasks (decision D46). The last step of the tour starts the first trip.
- Persons 1 and 2 used the monitor before decision D43, with no guide and no tour. The change came from the feedback of person 2.

## 11. Phase 5: report

| Report section | Source in this project |
|---|---|
| 1. Introduction. | Section 1 of this plan and the brief. |
| 2. Dataset and data preparation. | The audit files, section 3, and section 4. |
| 3. Deep learning fundamentals and model. | The recipe of section 7 and the model notes of each run. |
| 4. System design and implementation. | The application of section 10 and the package `ddd`. |
| 5. Experimental methodology. | Sections 5 and 8. The research questions of section 1. |
| 6. Results. | `results/replication/`, the fold results, and `results/final/`. |
| 7. Analysis and discussion. | Sections 8.3 and 8.4, and step 7 of section 9. |
| 8. Real-world evaluation. | The own recordings, the user test, and the cost numbers. |
| 9. Conclusion. | The answers to the 5 research questions. |
| 10. AI usage declaration. | `docs/AI_LOG.md`. |

Rules for the report:

- Each number comes from a result file.
- Each claim names its result file.
- Figures with persons come from own recordings with consent.

Status on 2026-11-17: `docs/report/draft.md` holds a draft of sections 1 to 7, written by the AI from the result files.
The owner checks and rewrites it. Sections 8 to 10 are TBD.
Status on 2026-12-03: sections 1, 4, and 8 of the draft follow decisions D25 to D31. Section 9 has a draft. Sections 8.3, 8.4, and 10 are TBD.
`scripts/check_numbers.py` lists each decimal number of the draft with no source file. On 2026-12-03, it listed a difference in section 7.4 that depends on the rounding. The line now gives the means.
On 2026-12-03, the table of `docs/AI_LOG.md` has one row for each note. The cells marked `OWNER` are open.
On 2026-12-03, the Google Doc "Laporan akhir: deteksi distraksi pengemudi (draf)" holds the Indonesian report with 9 figures (decisions D32 and D33).
The team edits the report in that Google Doc. Its source text and screenshots are in `data/report/`, out of git.
On 2026-12-03, `data/report/Laporan_Akhir_Deteksi_Distraksi_Pengemudi.docx` holds the final report in Word, with 26 pages (decisions D35 and P22).
Microsoft Word built it from `data/report/laporan_final.txt` with `data/report/build_word.py` and `data/report/word_finish.ps1`.
On 2026-12-05, the owner selected style B (decisions D36 and P23). Its source is `data/report/laporan_b.txt`, and only chapter 7 has the new form.
`data/report/Contoh_Gaya_B_Bab7.pdf` shows the title page and chapter 7 in style B. The other chapters wait for the approval of the owner.
On 2026-12-05, chapter 7 of `laporan_b.txt` shows its numbers in 3 tables and 3 charts (decisions D37 and P24).
`scripts/plot_figures.py` draws two new charts for it: `status_errors.png` and `scenarios.png`.
On 2026-12-05, `data/report/Laporan_Akhir_Deteksi_Distraksi_Pengemudi_v2.docx` holds the whole report in style B, with 27 pages (decision D38).
It has 10 chapters, 28 sections, 23 tables, and 12 figures. A third new chart, `data_drivers.png`, shows the images of each driver and the split.
The number check of `data/report/laporan_b.txt` listed only the 6 known numbers and the width of one figure.
The title block of the Word file holds placeholders for the names, the NIM numbers, and the lecturer. The owner fills them in.
On 2026-12-05, version 2 has 34 lists in its text, 21 of them numbered, and 28 pages (decision D39).
Decision D29 changed the forms of `docs/recording/user_test.md` to a fleet supervisor. Section 8.2 of the draft gives the method.
Decision D31 adds a Google Form in Indonesian. `docs/recording/user_test_form.gs` builds it in the Google account of the owner.
The owner made the form on 2026-12-03. Its public page has the 22 items of the script.
`scripts/plot_figures.py` makes the figures in `results/figures/`. `scripts/bootstrap_drivers.py` gives the interval of section 5.

## 12. Schedule

Decision D24: the deadline is about the second or third week of December 2026. The exact date is TBD.

| Week | Dates | Work | Complete after |
|---|---|---|---|
| 1 | 2026-11-14 to 2026-11-20. | Phase 0 and Phase 1. | Gate G1 has a result. |
| 2 | 2026-11-21 to 2026-11-27. | The "Must" rows of section 8.2. A first version of the application. The own recordings. | The models `best` and `live` are selected. |
| 3 | 2026-11-28 to 2026-12-04. | Phase 3. The user test. The report draft. The "Next" rows that fit. | All "Must" results are in the report draft. |
| 4 | 2026-12-05 to 2026-12-11. | The final report. A demonstration video. The "Last" row. | The owner submits. |

Cut rules:

- The "Must" rows, Phase 3, the application, and the report come first.
- If week 2 ends late, drop rows of section 8.2 in this order: E7, E5, E4, E8.

## 13. Compute

- The laptop has an NVIDIA RTX 3050 with 6 GB. It runs the tests, the data work, the speed tests, and the application.
- Decision D13: Colab Pro runs all training runs of Phase 2 on an L4, one run at a time.
- `scripts/run_queue.py` starts the runs of a queue file in order. It skips each run with a `metrics.json`.
- The first run measures the epoch time, the GPU use, the GPU memory, and the compute units per hour.
- One Claude Code session drives one notebook. This limit comes from the brief.
- The session drives the notebook through the Colab MCP server. `CLAUDE.md` gives the steps.
- Long jobs run in the background and write logs to Drive. Each epoch saves a checkpoint.
- Decision D14: while a job runs, the session runs a short check cell at least every 30 minutes.

Planned layout of the repository:

```
ddd/          package: data, splits, models, training, evaluation, metrics
configs/      one config file for each run type
scripts/      entry points for the command line
app/          the live application
tests/        tests for the split rules, the class map, the test lock, the metrics
notebooks/    one Colab notebook that starts scripts
splits/       split files with driver numbers only
results/      small result files that go in git
docs/         PLAN, LITERATURE, AI_LOG, and the report
data/         raw data, not in git
runs/         run folders, not in git
```

## 14. Risks

| Risk | Action |
|---|---|
| The StateFarm rules limit the data to the competition. | The owner asks the lecturer. After D7, no reserve dataset exists. |
| The extra files of ViT-DD do not download. | G1 reads R1. The owner gets a message. |
| The public code needs old library versions. | The project has its own training code. R0 cannot check it, because the public weights do not download. |
| The live camera view differs from the dataset view. | The guide for the camera position. The own recordings measure the effect. |
| The compute units run out. | Measure the cost in the first run. Train small models on the laptop. |
| 8 test drivers give an uncertain score. | Report each driver and a bootstrap interval. |
| StateFarm has images with no order in time. | Video tests use own continuous recordings only. |
| A person records in a moving car. | The rule is a parked car only. The consent form states it. |

## 15. Coverage of the guideline

| Rubric item | Weight | Where in this plan |
|---|---|---|
| Data preparation and experimental workflow. | 20%. | Sections 3 to 8. |
| Deep learning model construction. | 20%. | Sections 7 and 8.2. Own training code. |
| Model behavior and performance analysis. | 20%. | Sections 8.3, 8.4, and 9. |
| Real-world suitability and limitations. | 15%. | Section 9, steps 3 to 7. Section 14. |
| Working deep learning application. | 15%. | Section 10. |
| AI usage, checks, and reflection. | 10%. | `docs/AI_LOG.md` and section 10 of the report. |

## 16. Open points for the owner

- Decision D24: the lecturer approved the new topic.
- The answer of the lecturer about the StateFarm rules is open.
- The exact deadline is TBD. Decision D32 sets the report language to Indonesian.
- The number of persons for the own recordings is TBD.
- Decision D29 makes the plan of the owner of 2026-11-24 final: the persons of the user test use the fleet monitor on the demo videos.
- Decision D30 allows persons who act as a fleet supervisor. The user test has 5 persons or more.
- Plan of the owner on 2026-11-24, not final: the team members record the own videos. The application reads them as an extra input.
- Point for this plan: decision D23 says that the demo is not a result for the report. The answers of the user test are a result for report section 8.
- Decision P3 counts "talking to passenger" as distracted. The owner can change this.
- Decision P7 selects a desktop program. The owner can ask for a web page.
- Decision D27 selects a fleet monitor with a trip report on a local web page. `app/live.py` of P7 stays for one driver.
- Decision P8 sets the speed target. The owner can change the number.

## 17. Phase 6: the experiments as notebooks

Decision D53 starts this phase. The first runs of November 2026 used scripts, and the report says so.
The package `ddd` stays for the application and the tests.

### 17.1 The notebooks

The hours come from the start times in `logs/phase2_queue.log` on Drive, plus 7 minutes of setup for each notebook.
The sum is about 30 hours and about 59 compute units, at 1.94 units per hour. The runs are 44 runs with seed 42 and 18 runs of decision D57.
Decision D62 adds the 6 runs of notebook 10b, with about 3.4 compute units. Its time comes from the runs of notebook 09.

| Notebook | Content | Runs | Hours |
|---|---|---|---|
| `01_data_dan_split` | Counts, example images, the split by driver, and the augmentation. | None. | No GPU. |
| `pilot_uji_coba` | The three checks of section 17.3. | 1. | 0.6. |
| `02_replikasi_r1` | The standard ViT of the paper, and its test score. | 1. | 1.2. |
| `03_baseline_b0` | The R1 recipe on the 3 folds. | 3. | 2.7. |
| `04_e1_cnn` | MobileNetV3-Large, EfficientNet-B0, and ResNet-50. | 9. | 2.7. |
| `05_e1_transformer` | DeiT-III Small and Base, and the table of the 5 models. | 6. | 4.1. |
| `06_e2_pretrained_weights` | Random start weights for 2 models. | 6. | 1.9. |
| `07_e3_augmentasi` | No augmentation, and the paper set with no flip. | 6. | 2.3. |
| `08_e4_learning_rate` | The learning rates 0.0001 and 0.0009. | 6. | 2.3. |
| `09_e5_jumlah_driver` | 4 and 8 training drivers. | 6. | 1.5. |
| `10_uji_seed_flip` | The flip against no flip, with the seeds 43 and 44. | 12. | 4.5. |
| `10b_uji_seed_driver` | 8 training drivers with the seeds 43 and 44 (decision D62). | 6. | 1.8. |
| `11_uji_seed_model` | DeiT-III Base with the seeds 43 and 44, the summary of all runs, and the model choice. | 6. | 6.0. |
| `12_model_final` | The final training, the test score, the errors, and the changed test images. | 1. | 0.7. |

The notebooks read files of earlier notebooks: 05 reads 04, 06 reads 04 and 05, 07 reads 05, and 08 and 09 read 07.
Notebook 10 reads 05 and 07, and notebook 10b reads 07, 09, and 10. Notebook 11 reads 03 to 10, and notebook 12 reads 02 and 07.

### 17.2 Rules for each notebook

- The cells hold all code for the data, the model, the training, and the scores. They import nothing from `ddd` or `scripts/`.
- Each part starts with 1 to 3 short sentences in Indonesian: what the part does, and what comes next. The terms follow decision D60.
- The first cell prints the date, the GPU, and the library versions. A training cell prints one line for each epoch.
- The last cell lists each saved file with its size and its SHA-256 hash.
- The recipe values are equal to the configs of the first runs.
- A notebook that compares with an earlier notebook reads its saved file. It prints the name and the hash of that file.
- The notebooks run from the Drive folder `notebooks/`. The new runs go to `runs_notebook/`. The folder `runs/` of the first runs does not change.
- The conclusion text comes after the run, from the numbers in the output. In notebook 12, the speed on the laptop comes after the run too. No other cell changes after the run.

### 17.3 Steps

1. Write the notebooks. `tests/test_notebooks.py` runs their code and the code of `ddd` on small synthetic images. All losses and weights must be equal.
2. Run notebook 01, then the pilot on the L4. The pilot trains fold 0 of `e3_deit3_small_noflip` again. It must pass the checks below.
3. Run the notebooks 02 to 12 in order, one at a time (decision D13).
4. Copy the new files into `results/` and draw the figures again. A git tag keeps the old files. A table compares the old and the new scores.
5. Change the report: the numbers, 7 charts, the text about the scripts, and a table that names the notebook of each result.
6. Copy the new final model to the laptop for the application. Measure its speed there with `scripts/measure_speed.py`, write the speed in notebook 12, and take the report screenshots again.
7. The owner gives the notebooks to the lecturer in a private Drive folder. GitHub gets the versions of decision D56, with no Colab account name.

The checks of the pilot:

- Same start: the weights of DeiT-III Base in `timm` are equal to the file of the first runs.
- Same recipe: the training loss of epoch 0 differs from the first run by less than 0.00001.
- In the first runs, the same recipe differs by 0.0000008 at most, and a change of the flip by 0.0005 or more.
- Same numbers: two short runs in the deterministic mode are equal, for each of the 5 models.
- Long cells: the Colab MCP server starts a training cell, and its output stays in the notebook on Drive.

Status on 2026-12-22: step 1 is complete. On small images, all 62 runs of the notebooks 02 to 12 have the same losses and weights as `ddd`.
Notebook 01 ran on the laptop with all images. Its split is equal to the file `splits/statefarm_v2.json` of the first runs.
On 2026-12-24, the 6 runs of notebook 10b passed the same test of step 1. If the notebook takes other drivers than `ddd`, the test fails.

Status on 2026-12-23: notebook 01 ran on Colab with no error, and its split is equal to the first split. The pilot passed the first three checks and the repeat of the 5 models.
The loss of epoch 0 differs by 0.0000001 from the first run. Its files are in `results/notebooks/pilot_e3_deit3_small_noflip_f0/`.
The Colab MCP server did not connect. Thus the owner presses "Run all" in Chrome, and the AI reads the files on Drive.

The last epoch of the pilot has a validation macro F1 of 85.39. The first run of the same fold has 87.63. This is one pair of runs only.

- The seed, the images, and the config are equal. Rounding differences of the GPU grow during the 20 epochs.
- Thus the score of one fold can change by about 2 points with no change of the config.
- Notebook 07 trains this run again. Its values must be equal to the pilot. This tests the repeat across two sessions.
- After notebook 05, compare the new runs with the first runs, to measure this change on more folds.
- Then the owner decides whether E4 and E5 need more seeds. This decision comes before the runs of E4 and E5.

The owner runs the notebooks of step 3 one at a time. After each notebook, `data/notebook_build/watch.py` compares it with the first runs:

- It reads the scores, the loss of epoch 0, the order of the cells, the errors, and the source of the notebook.
- The first loss of notebook 02 differs by less than 0.00000001. Its source is equal to the repository, with no error.
- The limit for the loss of epoch 0 is 0.0002 for all models. The first limit of 0.00001 gave false alarms in the notebooks 04 and 07.
- The first runs had no deterministic mode, so GPU rounding changes this loss. The largest change so far is 0.00005, in notebook 04.
- On the laptop, GPU rounding changes this loss of MobileNetV3 by 0.00002 (`results/notebooks/loss_limit_mobilenetv3.json`). A run with no flip changes it by 0.04.
- For DeiT-III Small, the smallest effect of a changed augmentation on this loss is 0.00049, from the flip in fold 1 of the first runs.
- This loss cannot show a wrong learning rate, because epoch 0 uses the warm-up rate. Thus the script also compares the learning rate of each epoch.

| Notebook | Date | Score of the notebook | Score of the first run |
|---|---|---|---|
| `02_replikasi_r1` | 2026-12-23. | Accuracy 90.79, class-mean accuracy 90.34. R1 passes G1 again. | 89.46 and 89.16. |
| `03_baseline_b0` | 2026-12-23. | Mean macro F1 88.89, from 87.47, 91.20, and 87.99. | 88.16, from 86.57, 89.66, and 88.26. |
| `04_e1_cnn` | 2026-12-23. | Mean macro F1: MobileNetV3-Large 79.53, EfficientNet-B0 75.72, ResNet-50 83.71. | 79.21, 75.72, and 84.46. |
| `05_e1_transformer` | 2026-12-23. | Mean macro F1: DeiT-III Small 87.32, DeiT-III Base 89.21. | 88.34 and 88.27. |
| `06_e2_pretrained_weights` | 2026-12-24. | Mean macro F1 with random weights: DeiT-III Small 12.83, MobileNetV3-Large 42.91. | 8.85 and 40.87. |
| `07_e3_augmentasi` | 2026-12-24. | Mean macro F1 of DeiT-III Small: no augmentation 80.52, the paper set with no flip 88.50. | 81.77 and 89.39. |
| `08_e4_learning_rate` | 2026-12-24. | Mean macro F1 of DeiT-III Small with no flip: 86.62 with the learning rate 0.0001, and 85.46 with 0.0009. | 86.80 and 84.45. |
| `09_e5_jumlah_driver` | 2026-12-24. | Mean macro F1 of DeiT-III Small with no flip: 76.59 with 4 training drivers, and 86.90 with 8. | 76.57 and 86.03. |
| `10_uji_seed_flip` | 2026-12-24. | Mean macro F1 of DeiT-III Small over 3 seeds: 87.44 with the flip, and 87.85 with no flip. | None. The first runs used seed 42 only. |
| `10b_uji_seed_driver` | 2026-12-24. | Mean macro F1 of DeiT-III Small with no flip over 3 seeds: 86.17 with 8 training drivers, and 87.85 with 12. | None. The first runs used seed 42 only. |
| `11_uji_seed_model` | 2026-12-25. | Mean macro F1 over 3 seeds: DeiT-III Small 87.44, and DeiT-III Base 88.32. | None. The first runs used seed 42 only. |
| `12_model_final` | 2026-12-25. | Test drivers: accuracy 92.05, class-mean accuracy 91.62, and macro F1 91.43. | 91.97, 91.55, and 91.30. |

Two results of notebook 03 differ from the first run, with no change of a decision:

- Gray images lower the macro F1 of B0 by 0.41 points. The first run lost 3.58 points (`results/development/b0_gray.md`).
- The gray step of the notebook and the gray step of `ddd` agree on the first model. The new model loses little with both steps.
- Thus this change comes from the training, not from the code. The report must say that this value is not stable.
- Decision D17 stays. A smaller loss gives no new reason for more gray images.
- The epochs with the lowest validation loss have a mean macro F1 of 87.85, and the last epochs have 88.89. In the first run, they had 89.06 and 88.16.
- Thus the data gives no reason for an early stop, as before.

Notebook 04 gives the same order of the three CNN models. Seven of its nine runs change by less than 0.4 points:

- ResNet-50 loses 2.78 points in fold 2, from 79.04 to 76.26. This is the largest change of one run so far.
- In this fold, the losses of the epochs 0 and 1 are equal to 5 decimals. The two runs differ from epoch 2.
- Thus the cause is the same as in the pilot. The config and the images did not change.

Notebook 05 changes the order of the two DeiT-III models:

- DeiT-III Base is now 1.89 points above DeiT-III Small. In the first runs, it was 0.07 points below.
- Both transformers stay above the three CNN models.
- The final model does not change (decision P32). Notebook 11 compares the two models with 3 seeds.
- The report must not say that DeiT-III Small has the highest score of E1. Its size and its speed on the CPU are the reasons for this model.
- The text of the notebooks 06 to 12 makes no such claim. The AI read it before their runs.

Notebook 06 gives the same answer to E2, because the ImageNet weights are necessary for both models:

- Random weights lower the macro F1 of DeiT-III Small by 74.49 points, and of MobileNetV3-Large by 36.62 points.
- In the first runs, they lowered it by 79.50 and 38.34 points.
- DeiT-III Small with random weights changes by 7.26 points in fold 0. This is the largest change of one run so far.
- Its training accuracy stays near 10 for about 12 epochs, and then it rises. In the first runs, this rise came in fold 1, and almost not in the other folds.
- The report says that this model "does not learn". Its training accuracy now ends at 18.90, 23.18, and 21.67. Thus the report must say "learns very little in 20 epochs".
- The file `run_spread.json` below does not include these runs. It counts models with ImageNet weights only.

Notebook 07 gives the same order in E3, and the paper set with no flip wins again:

- Fold 0 with no flip is equal to the pilot in each epoch and each score. Thus the deterministic mode gives the same run in two Colab sessions.
- With no augmentation, the macro F1 is 6.80 points lower than with the paper set. In the first runs, it was 6.57 points lower.
- With no flip, the macro F1 is 1.18 points higher than with the paper set. In the first runs, it was 1.04 points higher.
- The change of each fold is +0.65, -1.55, and +4.43 points. Thus the gain is not in each fold, as before. Notebook 10 tests it with 3 seeds.
- The missed distracted images change their order. No flip now misses 314, and the paper set misses 496. The first runs had 637 and 438.
- The false alarms change their order too. No flip now gives 371, and the paper set gives 282. The first runs had 157 and 280.
- Thus the lower status recall in decision D19 is not stable between two runs. The report must change this statement.
- The finished video says that no flip misses more distracted images, 637 against 438. The new runs do not support this sentence.
- Gray images lower the macro F1 with no flip by 0.53 points. In the first runs, they lowered it by 1.26 points.
- The classes `c8` and `c9` and the driver p072 have the lowest scores again.

Notebook 08 gives the same answer to E4, because the learning rate 0.0003 has the highest score again:

- The learning rate 0.0001 is 1.87 points lower, and 0.0009 is 3.04 points lower. In the first runs, they were 2.59 and 4.94 points lower.
- The learning rate 0.0001 is 2.15 points better in fold 0, and it is worse in the folds 1 and 2. In the first runs, the signs were the same.
- The learning rate 0.0009 is worse in each fold, as before.
- E4 gets no more seeds, because both gaps are above the limit of decision D62. The gap of 0.0001 is only 0.11 points above this limit.
- The owner selected the limit before the run. Thus the AI did not change it after the result.

Notebook 09 gives the same order in E5, because more training drivers give a higher score again:

- From 4 to 8 drivers, the macro F1 rises by 10.31 points. From 8 to 12 drivers, it rises by 1.59 points.
- In the first runs, it rose by 9.46 and 3.36 points.
- With 4 drivers, the score is worse than with 12 drivers in each fold, as before.
- With 8 drivers, the score is 0.59 points better in fold 0, and it is worse in the folds 1 and 2. In the first runs, it was better in fold 2 only.
- Fold 0 with 8 drivers rises by 4.85 points, from 81.13 to 85.98. This is the largest change of one run with ImageNet weights so far.
- In this fold, the config, the images, and the learning rate of each epoch are equal in both runs. The loss of epoch 0 differs by 0.0000003.
- The value of 8 drivers gets the seeds 43 and 44, because its gap to 12 drivers is below the limit of decision D62.
- The report says that the score rises by 3.36 points from 8 to 12 drivers. It must wait for the mean of the 3 seeds.

Notebook 10 gives no clear difference between the paper set and the paper set with no flip:

- Over the seeds 42, 43, and 44, the mean macro F1 is 87.85 with no flip and 87.44 with the flip. The gap is 0.41 points.
- The standard deviation between the seeds is 1.18 points with no flip and 1.35 points with the flip. Thus the gap is smaller than this spread.
- With an equal seed and fold, no flip is higher in 4 of 9 pairs. With seed 44, it is lower in all 3 folds.
- The mean gain of no flip is +1.18 points with seed 42, +2.41 with seed 43, and -2.36 with seed 44.
- The final model does not change (decision P32). Both sets have the same model size and speed, so decision P34 gives no winner here.
- The report must say that the flip gives no clear gain and no clear loss. It must not say that no flip raises the score.
- The left and right hand pairs give 0 to 3 errors with no flip and 2 to 6 errors with the flip, in 15899 images. Thus both sets rarely confuse the hands.
- The missed distracted images are 314, 290, and 606 with no flip, and 496, 359, and 428 with the flip. The means are 403 and 428.
- The false alarms are 371, 380, and 236 with no flip, and 282, 503, and 300 with the flip. The means are 329 and 362.
- Thus one run cannot show which set misses fewer images. The report must change its sentence about 637 against 438.
- Between two equal runs with one seed, the standard deviation of a mean score is 0.66 points (`results/notebooks/run_spread_all.json`). A new seed changes the score more.
- Thus the limit of decision D62 can be too small, because it counts equal seeds only. The rule stays, because it came before the runs.

Notebook 10b gives a higher score with 12 training drivers than with 8, for each seed:

- Over the seeds 42, 43, and 44, the mean macro F1 is 86.17 with 8 drivers and 87.85 with 12 drivers. The gap is 1.68 points.
- The gap is 1.59 points with seed 42, 2.62 with seed 43, and 0.83 with seed 44.
- With an equal seed and fold, 12 drivers are higher in 7 of 9 pairs.
- The standard deviation between the seeds is 0.65 points with 8 drivers and 1.18 points with 12 drivers. The gap is larger than both.
- But the two ranges overlap. The best seed of 8 drivers has 86.90, and the worst seed of 12 drivers has 86.49.
- From 4 to 8 drivers, the macro F1 rises by 10.31 points with seed 42. With the mean of the 3 seeds for 8 drivers, it rises by 9.58 points.
- Thus more drivers still help, but the gain gets smaller. The report must say this, with 1.68 points in place of 3.36 points.
- One driver gives a large part of this gain. Driver p072 has a mean accuracy of 50.48 with 8 drivers and 72.16 with 12 drivers.
- With 12 drivers, the 15899 images have 262 fewer errors in the mean of the seeds. Driver p072 has 346 images and gives 75 of them.
- The left and right hand pairs give 28, 9, and 11 errors with 8 drivers, and 1, 0, and 3 errors with 12 drivers.
- No decision changes, because the final model trains on all 18 development drivers.

Notebook 11 gives no clear difference between DeiT-III Small and DeiT-III Base:

- Over the seeds 42, 43, and 44, the mean macro F1 is 88.32 with Base and 87.44 with Small. The gap is 0.87 points.
- The standard deviation between the seeds is 1.20 points with Base and 1.35 points with Small. Thus the gap is smaller than this spread.
- Base is 1.89 points higher with seed 42 and 2.63 points higher with seed 43. With seed 44, it is 1.90 points lower.
- With an equal seed and fold, Base is higher in 4 of 9 pairs.
- Thus both models count as equal, and the smaller and faster model wins (decision P34). This model is DeiT-III Small.
- DeiT-III Small has 21.68 million parameters and 18.52 frames per second on the CPU of the laptop. Base has 85.82 million and 5.89.
- The final model does not change (decision P32). Its reasons are the size and the speed, not the score.
- The report must give the higher mean of Base too. It must not say that Small has the higher score.
- One driver gives a large part of this gap. Driver p072 has a mean accuracy of 48.07 with Small and 73.80 with Base.
- With Base, the 15899 images have 157 fewer errors in the mean of the seeds. Driver p072 has 346 images and gives 89 of them.
- The missed distracted images are 461, 507, and 323 with Base, and 496, 359, and 428 with Small. The means are 430 and 428.
- The false alarms are 153, 313, and 546 with Base, and 282, 503, and 300 with Small. The means are 337 and 362.
- With this notebook, all runs on the development folds are complete.

Notebook 12 gives almost the same test scores as the first run of the final model:

- The accuracy is 92.05, the class-mean accuracy is 91.62, and the macro F1 is 91.43. Each score rises by 0.13 points or less.
- Single drivers change more. Driver p050 rises by 6.71 points, and driver p012 falls by 3.16 points.
- The final model has 1.26 points more accuracy than R1 of notebook 02. In the first runs, the difference was 2.51 points.
- The paired bootstrap gives a 95 percent interval from -1.01 to 4.02 points for this difference. The first interval was from -1.02 to 6.08.
- The final model is higher in 84.2 percent of the bootstrap samples. In the first runs, it was higher in 91.7 percent.
- Thus 8 test drivers again do not show that the final model is better than R1. The report already says this.
- The final model is higher on 6 of the 8 test drivers, as before. Driver p075 gives 78 of its 82 additional correct images.
- The classes `c9`, `c8`, and `c0` have the lowest F1 again, with 69.78, 81.71, and 81.94.
- The model misses 179 distracted images, and 159 of them are `c9`. The first run missed 163, with 134 of `c9`.
- The false alarms are 97, and the first run had 93.
- Brightness, contrast, blur, and noise lower the macro F1 by 1.21 points at most. In the first run, the largest loss was 1.66 points.
- A cover of 30 percent lowers the macro F1 to 47.63 and the status recall to 82.92. The first run had 47.24 and 88.18.
- Thus the report must change its statement that the status recall stays at 88.18 or more.
- The file `runs_notebook/test_access_log.csv` has two rows: R1 and the final model. Each model opened the test drivers one time (decision D55).
- All notebooks are complete. The next steps are the steps 4 to 7 of this section.

The file `results/notebooks/run_spread.json` compares 19 pairs of runs with an equal config, seed, and fold:

- The mean change of the 10 DeiT-III pairs is -0.03 points. Thus the notebooks do not move the scores to one side.
- The typical change of one DeiT-III fold is 1.52 points (root mean square), and the largest is 2.31 points.
- Thus the mean scores of two equal DeiT-III configs with one seed can differ by about 1.76 points (2 standard deviations).
- ResNet-50 changes by 2.78 points at most. MobileNetV3-Large and EfficientNet-B0 change by 0.37 points at most.
- In the first runs, the smallest gap of E4 is 2.59 points, and the smallest gap of E5 is 3.36 points. Both are above 1.76.
- The pilot lowers fold 0 of the reference run of E4 and E5. With this value alone, the smallest gaps become 1.85 and 2.62 points.
- Thus the learning rate 0.0001 against 0.0003 is the only close comparison of E4 and E5.
- Decision D62 gives the rule for more seeds in E4 and E5. The reference run is `e3_deit3_small_noflip` of notebook 07, with seed 42.
- The rule counts a gap in both directions, above or below the reference run.
- The reference run of notebook 07 has the mean macro F1 88.50. Thus a value of E4 or E5 from 86.74 to 90.25 gets more seeds.
- In the first runs, the learning rate 0.0001 has 86.80. This is inside the range, so notebook 08 can lead to one more notebook.
- The three other values of the first runs are outside the range: 84.45, 76.57, and 86.03.
- Notebook 08 gives 86.62 for the learning rate 0.0001. This is outside the range.
- Notebook 09 gives 76.59 for 4 drivers, outside the range, and 86.90 for 8 drivers, inside the range. Thus only the 8 drivers get more seeds.
- Notebook `10b_uji_seed_driver` trains these runs. It runs after notebook 10, because it reads the seeds 43 and 44 of the reference run there.

The file `results/notebooks/run_spread_all.json` has all pairs up to notebook 09. The runs with random weights are not in it:

- The typical change of one DeiT-III fold is 1.61 points in 27 pairs. The mean change is +0.02 points.
- With these pairs, the limit is 1.86 points. The limit of decision D62 stays 1.76, because it came before the runs of E4 and E5.
- With the learning rate 0.0001, the gap is 1.87 points. Thus this gap is as large as the change between two equal configs.
- The report must say this. The learning rate 0.0003 has the highest score, but it is not clearly better than 0.0001.

If the last check fails, the owner presses "Run all" one time for each notebook. The AI reads the progress from the Drive folder.
If the first check fails, install the versions of November: Pillow 11.3.0 and timm 1.0.31. Colab now has Pillow 13.0.0 and timm 1.0.32.

### 17.4 Limits

- The new scores differ from the first runs. Nobody knows the size of the difference before the runs.
- The user test and the video used the model of the first runs. The report says so.
- The changed test images are part of the one test unlock of the final model.
- Colab can stop an idle runtime, as on 2026-11-15. During a run, the browser tab stays open and the laptop stays awake.
- The speed on the laptop comes from a script, not from a notebook cell (decision D61). The file is `runs_notebook/speed_laptop.json`, a copy of `results/development/speed_laptop.json`.
- The short checks of `results/development/e2_checks.md` are not in the notebooks.
- E5 tests one choice of 8 drivers in each fold, with the 3 seeds too. Other drivers can give other scores.
- The exact day of the deadline in January 2027 is TBD.
