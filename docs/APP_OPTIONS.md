# Application options

Draft of 2026-11-30.
Decision D27 of `docs/PLAN.md`: the application is option F with option T.
The owner selected a local web dashboard with no new library. `app/fleet.py` holds it.

## Wishes of the owner for the screen

Answers of the owner on 2026-12-01. The draft in `app/fleet.py` and `app/fleet.html` came before these answers.

| Point | Choice of the owner |
|---|---|
| User. | A fleet supervisor in an office. |
| Main screen. | A video grid of all drivers. |
| Camera images. | Always visible. |
| Alert. | A red tile, a short sound, and a button "mark as handled". |
| Trip report. | A timeline, the time of each class, and the alerts with a frame. |
| Click on a tile. | A detail page: a large video, the 10 class scores live, and the trip report. |
| Visual style. | Style B: a dark control room. A dense video wall and an alert band. |
| Visual style on 2026-12-01. | Liquid glass in a bento grid. The accent is signal cyan. The font is the plain system font Segoe UI, in sentence case. The gradient lights the page, not the cards. |
| Model panel. | A button shows the model in use, its test scores, its cost, and all experiments. |

- The button keeps an alert in the list until the supervisor answers it.
- The log records the time from the alert to the button. This is the response time of the supervisor.
- The alert list has two parts: open and handled.
- Images always visible is a privacy limit. Report section 8 discusses it.

### Front-end references

The AI showed the owner 3 style directions on 2026-12-01. Each direction comes from the patterns of these products.

| Style | Pattern | Source |
|---|---|---|
| A. Light operations. | A video grid and an alert inbox at the side. | Samsara Safety Inbox: events sorted by driver, time, and type. |
| B. Dark control room. | A dense video wall and an alert band. Dark and light themes for a dim room. | Video management software, for example Nx Witness, Eagle Eye Networks, and Victor VMS. |
| C. Spotlight. | One large camera and small tiles. A click moves a tile into the spotlight. | Motive Live Check-in. |

- Samsara: https://samsara.com/blog/ai-powered-insights-intelligent-safety-inbox-built-for-action.
- Samsara: https://samsara.com/guides/fleet-faq/can-ai-dash-cams-detect-distracted-driving-behaviors.
- Motive: https://helpcenter.gomotive.com/hc/en-us/articles/6172891677597.
- Eagle Eye Networks: https://support.een.com/portal/en/kb/articles/layouts-in-enhanced-interface.
- Victor VMS: https://www.sdmmag.com/articles/94290-vms-flaunts-new-user-interface.
- The AI read the text of these pages. It did not see screenshots of the product screens.

## Option T: trip report

- The supervisor opens the report of one driver after a trip. A video upload does not exist yet.
- Each driver has a log with the columns of `app/live.py`. Its columns are `time`, `class`, `distracted`, `alert`, and the class scores.
- The report shows a timeline of the classes, the time of each class, and the list of alerts.
- Each alert shows one frame of its start. `app/fleet.py` saves it in `runs/fleet/`.
- A future video upload can run with no real-time limit. Then the CPU speed is no problem for this part.

## Option F with option T

- Page 1 shows all drivers live, as in option F.
- Page 2 shows the trip report of one driver, as in option T.
- Both pages use the same log of each frame.

## Other options, not selected

| Option | Target user | Reason for no selection |
|---|---|---|
| Assistant of a driving instructor. | An instructor. | It is close to F with T. |
| API with a small client. | A dashcam vendor. | The user test has no clear person. |
| Label assistant. | A dataset team. | The real-world problem is weak. |
| Attention map viewer. | A supervisor or an examiner. | It is an extra, not an application. It can join F with T later. |

## Option F: fleet monitor

Idea of the owner on 2026-11-30.

### Target user

- A supervisor of a fleet, for example a bus operator, a logistics company, or a driving school.
- The driver does not use the application. The supervisor watches many drivers on one screen.

### What the application does

1. Each car is one video source.
2. One process reads all sources and runs the final model on each frame.
3. Each driver has a `Smoother` and an alert, as in `ddd/live.py`.
4. One screen shows each driver: the status, the current class, the number of alerts, and the distracted time.
5. A list shows each alert event with its time and its driver.
6. One slot can read a live camera, for example a phone as a webcam (decision D22).

### Sources for the demo

- The demo videos in `data/demo/`, one for each driver, with the file `_truth.csv`.
- The videos of the test drivers use the final model (decision D23).
- The demo is not a result for the report (decision D23).
- StateFarm videos stay on the laptop. They do not go into public material.

### Two forms of the screen

| Form | Gain | Loss |
|---|---|---|
| Local web dashboard. | A page with a card for each driver and an event list. It looks like a tool of a supervisor. | New code for a small server and a page. |
| OpenCV grid. | Fastest. It uses `draw()` of `app/live.py` again. | Video tiles only, with no event table. |

The AI recommends the local web dashboard. The OpenCV grid has no good place for the trip report of option T.

### Open points

- Speed with many sources is TBD. One source runs at 18.52 FPS on the laptop CPU (`results/final/speed_laptop.json`).
- With 8 sources, each driver gets a part of that speed. A batch of frames or the laptop GPU can help. Measure it before a claim.
- The demo runs on one laptop. A real fleet sends data over a network. This is a limit for report section 8.
- Decision D29 changed the user test. The persons act as a supervisor, not as a driver. See `docs/recording/user_test.md`.
- A change of the target user changes report sections 1 and 8. The owner decides it.
