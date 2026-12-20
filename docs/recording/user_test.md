# User test of the fleet monitor

This file holds the plan and the forms of the user test (`docs/PLAN.md` section 10, decision D29).
Each person acts as a fleet supervisor and uses the fleet monitor `app/fleet.py` on the laptop.
The test needs no car. No camera records the person.
The guideline asks for the usability, the usefulness, the prediction interpretation, the workflow, the practical limitations, and the user satisfaction.
The persons fill in the consent and the question form as a Google Form in Indonesian (decision D31).
`user_test_form.gs` builds this Google Form. Its Indonesian text keeps the meaning of this file.
The tester fills in the task form on paper or in a copy of its Google Docs template.
A second Google Doc shows a filled example. Both docs are in Indonesian, because the tester reads each task aloud.

## Rules

- All answers are real. Do not fill in a value for a person who did not do the test.
- The report uses the task results, the answers, and the response times. It gives no model score of the demo (decision D23).
- The user test does not change the smoothing window or the alert time (`docs/PLAN.md` section 4).
- The test has 5 persons or more (decision D30).
- Decision D30 allows persons who act as a fleet supervisor (guideline section 17). The report says that the persons acted in this role.
- Persons 1 and 2 used the monitor with no tour. The tour and the page "Try the model" came from the feedback of person 2.
- From person 3 on, each person goes through the tour first (decisions D44 and D46).
- The report gives the results of all persons together and does not name the change of version (decision D45).

## Before the session

1. If the laptop has no final model, copy `config.json` and `last.pt` of `runs/final_deit3_small_noflip/` from Drive.
2. Make sure that `data/demo/` holds the videos of the 8 test drivers, with their `_truth.csv` files.
3. Start the monitor with the 8 test drivers and the own recording (decision D34). The command is below this list.
4. Open `http://127.0.0.1:8000` in a browser. The monitor opens with the tour (decision D46). Make the window fill the screen.
5. In the tour, click "ID". The tour then shows the Indonesian text, as the Google Form does (decision D31).
6. Send the link of the Google Form to the phone of the person.

```
.venv/Scripts/python app/fleet.py own=data/own/rec_20261125T155330_realtime.mp4 --mirror
```

The persons in the own recording agreed to its use (decision D34). It plays at its real speed, for about 2.5 minutes.
Each demo video has 300 frames. With 0.5 seconds for each frame, a trip lasts about 2.5 minutes, or longer on a slow laptop.
With the own recording on the wall, the demo videos played slower on this laptop, so a trip took longer.
The demo videos show the classes in the same order and at the same times. Thus most alerts open at about the same time.

## Plan of one session

1. On the phone, the person fills in parts 1 and 2 of the Google Form: the consent and the questions on the person.
   The tester gives the person code. The person keeps the form open on the phone.
2. The tester reads the role to the person: "You are a supervisor of a bus fleet. This screen shows the cameras of your drivers. Watch them, and handle each alert."
3. The person goes through the tour on the laptop, with no time limit (decision D44). No video plays and no alert opens during this time.
4. The person does not use the page "Try the model". The consent says that no camera records the person.
5. The tester gives no other help. If the person asks for help, the tester helps and writes it on the task form.
6. The person clicks "Mulai trip" in the last step of the tour. The terminal shows the folder of the new trip. Its name goes on the task form.
   If the person clicks "Lewati", the tour closes, and the person clicks "Start". The tester writes the skip on the task form.
7. The tester makes sure that the sound button of the monitor shows "Sound on". If it shows "Sound off", the tester clicks it one time.
   This click is not help. It keeps the sound the same for each person, because a browser plays a sound only after a click.
8. The tester reads each task to the person at its time. The person says aloud what they see and think.
9. The tester marks the result of each task on the task form.
10. After task 7, the tester stops the monitor with ctrl+c in the terminal.
11. The person fills in parts 3 and 4 of the Google Form and sends it.
12. The tester copies `alerts.csv` of the trip folder to the folder of the person. It holds the response time of each alert.

For the next person, start again at step 3 of the part "Before the session".

## Consent of the person

Part 1 of the Google Form holds this consent. The form asks for no name.

- The person uses the fleet monitor on the laptop of the team. No camera records the person.
- The tester writes the task results and short notes. The monitor writes the response time of each alert.
- The person writes the answers in the Google Form.
- The files use a person code, not a name. They stay in the Google account and on the private computer of the team, out of git.
- The report gives the results of all persons together, with no name.
- The person can stop at any time and need not give a reason.
- The files are deleted after the course ends.

| Item | Yes or no |
|---|---|
| I agree to the test and to the use of my answers in the report. |  |

The answer "no" ends the Google Form.

## Task form

| Field | Value |
|---|---|
| Person code. |  |
| Date and time. |  |
| Trip folder in `runs/fleet/`. |  |
| Own recording on the wall. | Yes or no. |

The result of a task is "done alone", "done with help", or "not done".
If the person marks each alert as handled before the end of the trip, task 1 is done.

| Task | Time | What the person does | Point | Result | Notes |
|---|---|---|---|---|---|
| 1. | During the trip. | Handle each alert: look at the frame, and click "Mark handled". | Workflow. |  |  |
| 2. | During the trip. | Name one driver who is distracted now, and the class of that driver. | Interpretation. |  |  |
| 3. | During the trip. | Find one tile where the class differs from the true class of the demo. | Interpretation. |  |  |
| 4. | After the trip. | Open the detail page of one driver. Name the class with the highest score. | Interpretation. |  |  |
| 5. | After the trip. | On the detail page, name the distracted share and the class with the most time. | Usefulness. |  |  |
| 6. | After the trip. | Open the model panel. Say how well the model works on new drivers. | Interpretation. |  |  |
| 7. | After the trip. | Start a new trip. | Workflow. |  |  |

## Question form

Parts 2 to 4 of the Google Form hold the Indonesian text of this form.

Part 2, the questions on the person, before the tasks:

| Question | Answer |
|---|---|
| Person code. |  |
| Work or study of the person. |  |
| Experience with a fleet, a control room, or a wall of cameras. | Yes or no. |

Part 3, after the tasks. Give a mark from 1 to 5 for each statement. 1 is "I do not agree at all". 5 is "I agree fully".

| Statement | Mark |
|---|---|
| 1. The monitor was easy to use without help. |  |
| 2. I understood the status of each driver on the wall. |  |
| 3. I understood the class and the score on a tile. |  |
| 4. I saw each new alert quickly. |  |
| 5. The button "Mark handled" fit my work with the alerts. |  |
| 6. The detail page showed me the behavior of a driver during the trip. |  |
| 7. The model panel told me how well the model works. |  |
| 8. I find such a monitor useful for a real fleet. |  |
| 9. Overall, I am satisfied with the monitor. |  |

Part 4, the short answers. Each answer is optional, so that no person writes an answer only to finish the form.

| Question | Answer |
|---|---|
| What did the monitor do well? |  |
| What did the monitor do wrong, or what was not clear? |  |
| Do you need the camera image to decide on an alert, or is the class enough? |  |
| Which change do you want first? |  |

## Results

- Download the answers of the Google Form as a CSV file to `data/user_test/`. The folder `data/` is not in git.
- Put the task form and the `alerts.csv` of each person in `data/user_test/<person code>/`.
- Use codes such as `u01`, not names. The Google Form keeps the consent of each person.
- Report only the results of real sessions. The report gives the number of persons with each result.
- The response time of an alert is the column `response` of `alerts.csv`, in seconds.
- Most demo alerts open at about the same time. Thus the response time of a later alert includes the time for the earlier alerts.
