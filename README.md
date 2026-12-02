# MultimediaExperSystems

object detection + activity recognition expert system. it watches a person, works out what objects
they are holding and what their body is doing, then uses a small rule engine to decide the activity
(waving, talking on the phone, using the phone, drinking, reading, carrying, stationary).

the whole thing is built out of the modules from the milestone 2 design.

## running it

```
python app.py --source 0                  # webcam
python app.py --source clip.mp4            # a video file
python app.py --source photo.jpg           # a single image
python app.py --source clip.mp4 --no-display --save out.mp4 --log out.csv
```

press q to quit. the event log (time, id, position, which rules fired) gets written to events.csv,
and --save writes the annotated output (an image for an image source, an mp4 otherwise).

`pip install -r requirements.txt` for the deps (see the comment for the cpu torch build). on a
nixos box with no cuda, `./run_local.sh --source 0` builds a venv and runs it on cpu (about 6-7 fps
with the nano models).

`python make_demo.py demo.mp4` renders a short synthetic clip of each activity firing, handy for a
preview since a still image on its own only ever says "unknown".

## how it works

two models do the seeing:

- yolo26n, object category detector, gives boxes + confidence (also finds the person)
- yolo26n-pose, keypoint detector, only returns anything when it sees a person

we don't ask a model for the relationships between keypoints because we don't have the facts that
led to them. instead we calculate those facts ourselves (is the arm moving, is the hand on an object,
is the wrist near the head) and run forward chaining over them.

pipeline per frame:

```
capture -> detect objects -> estimate pose -> track -> extract facts -> inference -> draw + log
```

## the files (one per module in the design)

- capture.py        VideoSource, reads webcam / video / image
- preprocess.py     FramePreprocessor, resize + tensor
- detection.py      Detection data class + ObjectDetector
- pose.py           Person + PoseEstimator
- tracking.py       ObjectTracker (keeps ids, confirms objects), Fact, FactExtractor
- knowledge.py      Rule, KnowledgeBase, WorkingMemory, pattern matching
- engine.py         InferenceEngine, forward chaining
- output.py         ResultRenderer, EventLogger
- app.py            App, the controller
- rules.json        the rules R1-R11

## the rules

the facts the extractor produces (human_present, arm_moving, holding_object(x), wrist near head,
etc.) feed the rules in rules.json. the engine fires them in priority order until nothing new comes
out, so stage 1 rules run before stage 5 ones. an example chain:

```
human_present -> R1 arm_moving -> R3 check the hand -> R4 holding a cup -> R8 drinking
```

coco object ids and what the detector can find:
https://docs.ultralytics.com/datasets/detect/coco
