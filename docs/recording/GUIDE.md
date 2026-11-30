# Guide for the own recordings and the live test

This guide tells you where to put the camera and how to record each person.
`docs/PLAN.md` sections 3.3, 9, and 10 give the rules. Decisions D21 and D22 apply.

## Safety and consent

- Record in a parked car only. The engine is off, and the parking brake is on.
- Do not record a person in a car that moves.
- Each person signs the consent form before the first recording. See `consent_form.md`.
- A person can stop at any time. Then delete the files of that person.

## The car and the camera

- The car of the project has the steering wheel on the right (right-hand drive).
- The StateFarm cars have the steering wheel on the left. Their camera sits on the passenger side and sees the driver from the side.
- Thus put the camera on the passenger side, on the left of the driver.
- The view is then a mirror of the StateFarm view. Run the app with `--mirror` (decision D21).
- The camera is a phone. For the live test, the phone is a webcam of the laptop (decision D22).

## The camera position

Copy the StateFarm view as well as you can:

1. Put the phone at the passenger seat, at about the head height of a passenger.
2. Aim the phone at the driver from the side. Turn it a little toward the front of the car.
3. Hold the phone on its side, so the frame is wider than it is high. Fix the phone with a clamp or a stand.
4. Make sure that the frame shows the head, the upper body, both hands, and the steering wheel of the driver.
5. Make sure that the steering wheel is near the side of the frame that points to the front of the car.
6. If the phone has a 4:3 video size, use it. StateFarm images are 640 by 480 pixels, a 4:3 frame.

If the video is wider than 4:3, put the driver in the middle of the frame.
The app cuts a square from the middle of each frame. Thus a wide frame loses more of its sides.

## Light

- Record in daylight. If possible, park the car in shade.
- Do not aim the camera into the sun.
- Do not use a light that points at the face of the driver.

## Connect the iPhone to the Windows laptop

Windows has no built-in iPhone webcam. Apple Continuity Camera works on a Mac only.
This guide uses DroidCam. Its free video size is 640 by 480 pixels, the size of the StateFarm images.
Camo and iVCam also work as a webcam, but their steps are different. The AI did not test these apps.

### Before you go to the car

1. On the laptop, copy `config.json` and `last.pt` of `runs/final_deit3_small_noflip/` from Drive.
2. On the iPhone, install "DroidCam Webcam & OBS Camera" from the App Store.
3. Open DroidCam on the iPhone. Allow the camera. Do not allow the microphone, because the app needs no sound.
4. On the iPhone, set Settings, Display & Brightness, Auto-Lock to Never. Then the screen stays on.
5. Do the steps of one of the two ways below at home first, and make sure that the view opens.

### Way A: Wi-Fi, with no program on the laptop

The DroidCam app sends a video stream on the network. `app/live.py` opens the stream address in place of a camera number.

1. Put the iPhone and the laptop on the same network.
2. In a car with no Wi-Fi, turn on the Personal Hotspot of the iPhone. Then connect the laptop to it.
3. Open DroidCam on the iPhone. The app shows a Wi-Fi IP address and a port, for example `192.168.1.5` and `4747`.
4. Start the app on the laptop: `.venv/Scripts/python app/live.py http://192.168.1.5:4747/video --mirror`.
5. Use the address and the port that your iPhone shows.

Only one program can read the stream at a time. Close the DroidCam client and the browser first.

### Way B: USB, with the DroidCam client

1. On the laptop, install the Apple Devices app from the Microsoft Store. It gives the USB driver of the iPhone.
2. On the laptop, install the DroidCam client for Windows from `https://www.dev47apps.com/`.
3. Connect the iPhone with a cable that carries data. Do not use a USB hub.
4. On the iPhone, accept "Trust This Computer".
5. Open DroidCam on the iPhone. Then open the DroidCam client on the laptop, select the USB connection, and click Start.
6. The client adds a webcam to Windows. Start the app with its number: `.venv/Scripts/python app/live.py 1 --mirror`.

If the number 1 does not open the phone, try 2 or 0.
Some anti-virus programs stop the USB connection.

## Check the view before you record

1. Connect the phone by way A or way B, and start the app with `--mirror`.
2. The driver sits still with both hands on the wheel. The status must show "SAFE".
3. If the status is wrong, move the phone, and try again.
4. Press q to stop the app.

## Record from the laptop

The app records the camera from the laptop. Thus you do not copy files from the phone.

1. Start the app with the folder of the person: `.venv/Scripts/python app/live.py 1 --mirror --record-dir data/own/s01`.
   For way A, use the stream address in place of the number 1.
2. Make the view correct as in the section above.
3. Press r to start a recording. A red "REC" mark shows on the screen.
4. Press r again to stop the recording. The terminal shows the path of the file.
5. Press q to stop the app. An open recording closes first.

Each file has the name `rec_<date>T<time>.mp4`.
The file holds the camera frames without the text and the bars of the app, and without the mirror flip.
Thus the app can score the file again later with `--mirror`.
The file has 15 frames each second. If the app is slow, the video time still follows the clock.
A pause with the space key adds no time to the file.

## The recordings of each person

Each person does two recordings. The labels use the real hand of the person.

1. Ten short clips, one clip for each class. Each clip is about 10 seconds (decision P19).
2. One continuous recording. The person starts with safe driving. Then the person does each action for about 10 seconds, with safe driving between the actions.

| Code | Action |
|---|---|
| `c0`. | Safe driving: both hands on the wheel, eyes to the front. |
| `c1`. | Texting with the right hand. |
| `c2`. | A phone call with the right hand. |
| `c3`. | Texting with the left hand. |
| `c4`. | A phone call with the left hand. |
| `c5`. | Use of the radio or the screen of the car. |
| `c6`. | Drinking. |
| `c7`. | Reaching behind. |
| `c8`. | Hair and makeup. |
| `c9`. | Talking to a passenger. |

For `c9`, a helper sits behind the passenger seat, out of the view of the camera. The driver turns the head and talks to the helper.

## The label file

Write one CSV file for each video. The file has the same name as the video, with `_labels.csv` at the end.
`labels_example.csv` shows the columns:

- `start_seconds`: the start of the action in the video.
- `end_seconds`: the end of the action in the video.
- `class`: the StateFarm code of the action, by the class name and the real hand.

The app reads the start and the class. Use `--truth` to show the true class on the screen.

The label tool writes this file: `.venv/Scripts/python scripts/label_video.py VIDEO.mp4`.

1. Press space to play the video. Stop it at the first frame of an action.
2. Press the number of the class, for example 6 for `c6`. The action starts at this frame.
3. Find the frame where the action ends. Press 0 for safe driving, or the number of the next action.
4. Press q to save and stop. The tool continues the same file at the next start.

The arrow keys go 1 second back or forward. The keys `,` and `.` go 1 frame.
The key x deletes the start of the action at this frame. The color bar at the bottom shows all actions.

## Score a recording

1. Run the app on the video with the label file: `.venv/Scripts/python app/live.py VIDEO.mp4 --mirror --truth LABELS.csv --no-show`.
2. The terminal shows the path of the log.
3. Score the log: `.venv/Scripts/python scripts/score_own.py LOG.csv`.

The script writes a JSON file in `runs/own_scores/`, for a check only. Decision D26: the report gives no score of the own recording.
The class of each frame is the smoothed class of the app. For the raw class, add `--window 1` to the app.

## Where the files go

- Put the files of each person in `data/own/<person code>/`. Use codes such as `s01`, not names.
- The folder `data/` is not in git. Do not put the recordings on a public drive.
- Keep the signed consent forms on paper or in a private folder.

## Persons and the split

- No person is in two parts of a split.
- With 6 persons or more, half of the persons select the smoothing values. The other half is the test.
- With fewer persons, the smoothing values stay at the values of decision P18. All persons are the test.
