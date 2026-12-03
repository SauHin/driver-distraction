# Project overview (draft)

Draft of 2026-11-17 for the owner. This file is not part of the plan.
`docs/PLAN.md` is the authority. Each number below comes from the result file that its section names.
Each score is the value of the result file times 100, with 2 decimals.

## The project in short

- A camera at the side of the driver takes RGB images.
- A deep learning model gives one of 10 classes for each image.
- Class `c0` is safe driving. The other 9 classes are distracted.
- The application shows the class and the status live. It gives an alert after a continuous distraction.
- The deliverables are the application and a technical report.

## The result in short

- The final model is DeiT-III Small with ImageNet weights, the paper augmentation with no flip, and the learning rate 0.0003.
- On the 8 locked test drivers, its accuracy is 91.97 and its macro F1 is 91.30.
- The replication R1 reached an accuracy of 89.46. The paper gives 90.36.
- The final model has about a quarter of the parameters of R1. It processes 18.52 frames per second on the laptop CPU.
- The largest error: talking to the passenger, with the prediction "safe driving".

## The data

StateFarm has 22,424 labeled images of 26 drivers. Source: `results/data_audit/statefarm.json`.

The split is by driver. Thus each score measures persons that the model did not see in training.

```
StateFarm, 26 drivers
├── Test part: 8 drivers, 6,525 images
│     Locked. Only R1 and Phase 3 score it.
└── Development part: 18 drivers, 15,899 images
      3 folds. Each fold trains on 12 drivers and scores the other 6.
```

- The file `splits/statefarm_v2.json` holds the drivers of each part and fold.
- Limit: the test drivers sit in the same cars as the development drivers. Thus the test measures new persons in known cars.
- All images are 640 by 480 pixels.
- The drivers have different numbers of images. For example, p072 has 346 images, with 2 images of `c7` and 6 images of `c5`.

| Code | Class | Status |
|---|---|---|
| `c0`. | Safe driving. | Safe. |
| `c1`. | Texting, right hand. | Distracted. |
| `c2`. | Phone call, right hand. | Distracted. |
| `c3`. | Texting, left hand. | Distracted. |
| `c4`. | Phone call, left hand. | Distracted. |
| `c5`. | Radio. | Distracted. |
| `c6`. | Drinking. | Distracted. |
| `c7`. | Reaching behind. | Distracted. |
| `c8`. | Hair and makeup. | Distracted. |
| `c9`. | Talking to passenger. | Distracted. |

## Words in this file

| Word | Meaning |
|---|---|
| Validation drivers. | The drivers that a run does not train on. The run scores them. |
| Fold model. | A model that trains on the 12 training drivers of one fold. |
| Final model. | The selected model, trained on all 18 development drivers. |
| Epoch. | One pass through all training images. Each run has 20 epochs. |
| Accuracy. | The share of images with the correct class. |
| Class-mean accuracy. | The mean of the accuracy of each class. |
| Macro F1. | The mean F1 of the 10 classes. F1 joins precision and recall in one score. |
| Status scores. | Precision, recall, and F1 of "distracted" against "safe". The alert uses the status. |
| Augmentation. | Random changes to training images, for example a crop, a flip, or a color change. |
| Recipe. | The full list of training values: model, start weights, epochs, learning rate, and augmentation. |
| Gate G1. | The pass rule of the replication. |
| Test lock. | Code that refuses the test drivers unless a run sets an unlock flag with a reason. |
| FPS. | Frames per second: the number of images that the laptop processes in one second. |

## Phases and status

| Phase | Work | Status on 2026-11-17 |
|---|---|---|
| 0. Setup. | Package, split, data audit, and Colab notebook. | Done. |
| 1. Replication. | Train R1 and score the test drivers one time. | Done. G1 passed. |
| 2. Development. | Experiments on the 3 folds. | B0 and E1 to E4 done. E5, E7, and E8 not started. |
| 3. Final evaluation. | Train the selected model on 18 drivers. Score the test drivers a second time. | Steps 1 and 2 done. Steps 4 to 7 TBD. |
| 4. Application. | Live program, own recordings in a parked car, and a user test. | First program done. Recordings and user test not started. |
| 5. Report. | The 10 sections of the guideline. | Not started. |

## The experiments

The experiments of Phase 2 use the mean scores of the 3 folds. No experiment reads the test drivers.

| ID | Question | Answer |
|---|---|---|
| R1. | Does the paper recipe reach the paper score on new drivers? | Yes. G1 passed. |
| B0. | What is the baseline on the folds? | Macro F1 88.16. |
| E1. | Which model size fits live use? | DeiT-III Small: the highest macro F1, and fast enough. |
| E2. | Do ImageNet start weights help? | Yes, by a large amount. |
| E3. | Does augmentation help? Does the flip hurt? | Augmentation helps. With no flip, the macro F1 is a little higher. |
| E4. | How much does the learning rate change the score? | The default value is best. 3 times the default costs 4.94 points. |
| E5. | How many training drivers does the model need? | Not started. Priority "Next". |
| E8. | Does smoothing over time help on video? | Not started. It needs own video. |
| E7. | Which layers must train? | Not started. Priority "Last". |
| E6. | Does an emotion task help? | Void after decision D9. |

### R1: the replication

Source: `results/replication/scores.md`.

- R1 is the standard ViT of the ViT-DD paper, a DeiT-III Base model. It trains on the 18 development drivers.
- The weights and face crops of the paper do not download. Thus R1 is the only replication run (decision D9).
- The pass rule (decision D3): 5 points or less below the paper score of 90.36. Thus 85.36 or more.

| Score | Paper | R1 |
|---|---|---|
| Accuracy. | 90.36. | 89.46. |
| Class-mean accuracy. | No value. | 89.16. |
| Macro F1. | No value. | 88.93. |
| F1 of the status. | No value. | 96.94. |

- Both R1 scores reach 85.36. Thus G1 passed, and Phase 2 started.

### B0: the baseline on the folds

Sources: `b0_folds.json`, `b0_fit.md`, `b0_gray.md`, and `b0_errors.md` in `results/development/`.

- B0 is the R1 recipe on each of the 3 folds. It is the reference of Phase 2.
- The mean over the folds: accuracy 88.31, macro F1 88.16.
- Fit: the training accuracy is 99.99 or more in the last epoch. The validation accuracy is 10.30 to 13.45 points lower.
- The validation score does not fall in the late epochs. Thus the curves show no classic overfit.
- The real problem is the gap to new drivers.
- Gray images lower the macro F1 by 3.58 points. Thus the model uses color, but most of its score stays with no color.
- Safe driving against talking to the passenger gives 31.86 percent of the errors.
- Other classes with the prediction "hair and makeup" give 37.57 percent of the errors.

### E1: model size

Source: `results/development/e1.md`. F1 is the mean macro F1 of the folds. FPS is measured on the laptop.

| Model | F1 | MB | GPU FPS | CPU FPS |
|---|---|---|---|---|
| MobileNetV3-Large. | 79.21. | 16.27. | 50.27. | 43.51. |
| EfficientNet-B0. | 75.72. | 15.62. | 50.17. | 35.52. |
| ResNet-50. | 84.46. | 90.06. | 61.93. | 17.73. |
| DeiT-III Small. | 88.34. | 82.76. | 61.96. | 18.52. |
| DeiT-III Base. | 88.27. | 327.45. | 52.27. | 5.89. |

- DeiT-III Small has the highest F1. DeiT-III Base is 0.07 points lower, with about 4 times the parameters.
- All five models reach the live target of 5 FPS (decision P8).
- The three CNN models score lower than the two DeiT-III models.
- The owner selected DeiT-III Small for E2 and E3 (decisions D15 and D16).

### E2: start weights

Sources: `results/development/e2.md` and `results/development/e2_checks.md`.

| Model | Start weights | F1 |
|---|---|---|
| DeiT-III Small. | ImageNet. | 88.34. |
| DeiT-III Small. | Random. | 8.85. |
| MobileNetV3-Large. | ImageNet. | 79.21. |
| MobileNetV3-Large. | Random. | 40.87. |

- DeiT-III Small with random weights did not learn in 20 epochs. Four short checks of it on the laptop gave the same result.
- A short check of MobileNetV3-Large with random weights learned.
- Thus the owner added MobileNetV3-Large with random weights (decision D18).
- With random weights, MobileNetV3-Large learns the training images, but its F1 is 38.34 points lower.
- Thus pretraining is necessary with 18 development drivers.

### E3: augmentation

Sources: `results/development/e3.md` and `results/development/e3_errors.md`.

| Augmentation | F1 |
|---|---|
| None. | 81.77. |
| The paper set. | 88.34. |
| The paper set with no flip. | 89.39. |

- With no augmentation, the F1 is 6.57 points lower than with the paper set.
- With no flip, the F1 is 1.04 points higher. The change of each fold is +0.58, -0.80, and +3.35.
- The paper set with no flip wins E3 (decision P16).
- But with no flip, more distracted images have the prediction "safe": 637 against 438.
- With no flip, fewer safe images have a distracted prediction: 157 against 280.

### E4: learning rate

Source: `results/development/e4.md`. The model is the winner of E3 (decision P17).

| Learning rate | F1 |
|---|---|
| 0.0001. | 86.80. |
| 0.0003. | 89.39. |
| 0.0009. | 84.45. |

- The default value 0.0003 gives the highest F1.
- All three values fit the training images to 99.92 or more. Thus the learning rate changes the score on new drivers only.

## Selection of the model

- `best`: the highest mean macro F1 on the validation folds.
- `live`: the highest mean macro F1 among the models that reach 5 FPS on the laptop.
- After E4, both rules select DeiT-III Small with the paper set and no flip. The owner approved it (decision D19).
- Its lower status recall on the folds is a known cost. See E3.

## Final evaluation

Source: `results/final/scores.md`. This is the second unlock of the test lock. No design choice uses these scores.

- The final model trains on the 18 development drivers for 20 epochs. The sum of its epoch times is 1611.57 seconds on the L4.
- It scores the 8 test drivers one time, in the last epoch.

| Score | Final model | R1 | Paper |
|---|---|---|---|
| Accuracy. | 91.97. | 89.46. | 90.36. |
| Class-mean accuracy. | 91.55. | 89.16. | No value. |
| Macro F1. | 91.30. | 88.93. | No value. |
| Precision of the status. | 98.38. | 96.50. | No value. |
| Recall of the status. | 97.19. | 97.38. | No value. |
| F1 of the status. | 97.78. | 96.94. | No value. |

- The accuracy of the test drivers is from 79.87 (p050) to 97.02 (p041).
- 134 images of talking to the passenger have the prediction "safe driving". This is 23.67 percent of that class.
- 24 images of texting with the right hand have the prediction "texting, left hand". The folds gave no such error.

## The application

Sources: `app/live.py`, `ddd/live.py`, and `docs/PLAN.md` section 10.

- The program reads a camera, a video file, or an image file. It shows the status, the class, the class scores, and an alert.
- Each frame goes through the same steps as the evaluation. A test checks this.
- It takes the mean scores of the last 5 frames. The alert starts after 2.0 seconds of a distracted status (decision P18).
- It writes each frame to a log file.
- `scripts/make_demo_video.py` makes a demo video of each development driver, with the true class on the screen.
- A demo video uses the fold model that did not train on its driver. The demo is not a result for the report.
- The program did not read a camera in a car yet.

## Next steps

1. Write a guide for the camera position. Record own clips in a parked car, with the consent of each person.
2. Phase 3 step 5: score changed test images, for example with blur or noise (decision D20).
3. Phase 3 step 6: measure the cost of the final model on the laptop.
4. Phase 3 step 4 and E8: score the own clips, and compare the smoothing values.
5. Do the user test with the application.
6. Write the report.

## Open points for the owner

- The approval of the new topic by the lecturer.
- The answer of the lecturer about the StateFarm rules.
- The exact deadline and the report language. Both are TBD.
- The number of persons for the own recordings and the user test. TBD.
- Decision P3 counts talking to the passenger as distracted. This class gives the most missed alerts.

## Where to read more

- `docs/PLAN.md`: the full plan, the decisions, and the rules.
- `docs/LITERATURE.md`: the papers and their scores.
- `results/`: each result file with its sources and its "Not checked" list.
