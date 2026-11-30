# MultimediaExperSystems
quick description

so far i have base facts in inference file, we compute inferences with those

the read_video file is messy and not organized but in that file i check whether a hand holds a phone

that calculation generally as follows:

1. load in object detector model (yolon) and keypoint/pose detector model (yolo26n-pose)
2. iterate through boxes/objects to see if id = 67 = phone and confidence of object > 0.5
3. get midpoint x and y value of the confidence box for the phone
4. get wrist keypoint data, then form a circle 0.6 * length of forearm around wrist keypoint
5. if phone midpoint in that circle then could say that hand is holding phone

generally, facts file should run and then that should be passed to the inferencing function, that information
should pass back so we can output (however you see fit)

two models:
yolon - object category detector, provides confidence levels (also use for person)
yolon-pose - keypoint detector which detects only if it detects a person

to perform inferences, we aren't using a model to find relationships on the key points because
we don't have access to the facts that led to them, here we calculate those facts then perform inferencing

Link to some ultralytics info and ids of objects that can be detected by object detector:
[
](https://docs.ultralytics.com/datasets/detect/coco)

