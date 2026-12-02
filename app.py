import argparse
import time
import cv2

from capture import VideoSource
from detection import ObjectDetector
from pose import PoseEstimator
from tracking import ObjectTracker, FactExtractor
from knowledge import KnowledgeBase, WorkingMemory
from engine import InferenceEngine
from output import ResultRenderer, EventLogger

'''
App is the controller that ties the whole pipeline together. configure() reads the command line,
run() builds the modules and loops over frames:

    capture -> detect objects -> estimate pose -> track -> extract facts -> inference -> draw + log

the inference engine runs once per person, so each person gets their own activity. results are
drawn on the frame and written to the event log csv.
'''

ACTIVITY_PREFIX = "activity"


class App:
    def __init__(self):
        self.args = None
        self.running = False

    def configure(self, argv=None):
        parser = argparse.ArgumentParser(description="multimedia expert system, object + activity detection")
        parser.add_argument("--source", default="0", help="webcam index, video file, or image path")
        parser.add_argument("--weights", default="yolo26n.pt")
        parser.add_argument("--pose-weights", default="yolo26n-pose.pt")
        parser.add_argument("--rules", default="rules.json")
        parser.add_argument("--log", default="events.csv")
        parser.add_argument("--conf", type=float, default=0.5)
        parser.add_argument("--no-display", action="store_true")
        parser.add_argument("--save", default=None, help="write the annotated output (image or mp4) here")
        parser.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = no limit)")
        self.args = parser.parse_args(argv)
        return self.args

    def run(self, argv=None):
        if self.args is None:
            self.configure(argv)
        args = self.args

        source = VideoSource(args.source)
        source.open()

        detector = ObjectDetector(args.weights, args.conf)
        detector.load_model()
        pose_estimator = PoseEstimator(args.pose_weights)
        pose_estimator.load_model()

        tracker = ObjectTracker()
        extractor = FactExtractor(fps=source.fps)

        kb = KnowledgeBase(args.rules)
        kb.load()
        engine = InferenceEngine(kb)

        renderer = ResultRenderer()
        logger = EventLogger(args.log)
        writer = None

        self.running = True
        frame_idx = 0
        start = time.time()
        while self.running:
            ret, frame = source.read_frame()
            if not ret:
                break

            detections = detector.detect(frame)
            people = pose_estimator.estimate(frame)
            tracker.update(detections, frame_idx)

            t = frame_idx / source.fps if source.fps else 0.0
            per_person, global_facts = extractor.extract(people, tracker, frame_idx, t)

            results_by_person = {}
            for person in people:
                wm = WorkingMemory()
                for fact in global_facts:
                    wm.assert_fact(fact.name, fact.args(), confidence=fact.confidence, frame=frame_idx)
                for fact in per_person.get(person.id, []):
                    wm.assert_fact(fact.name, fact.args(), confidence=fact.confidence, frame=frame_idx)

                fired = engine.run(wm, frame=frame_idx)
                activities = self._activities(wm)
                results_by_person[person.id] = {"activities": activities}

                position = person.get_keypoint(0) or (
                    (person.box[0] + person.box[2]) / 2.0,
                    (person.box[1] + person.box[3]) / 2.0,
                )
                logger.log_event(frame_idx, t, person.id, position, activities, [r[0] for r in fired])

            annotated = renderer.draw(frame, detections, people, results_by_person)

            if args.save:
                if source.is_image:
                    cv2.imwrite(args.save, annotated)
                else:
                    if writer is None:
                        h, w = annotated.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(args.save, fourcc, source.fps or 20.0, (w, h))
                    writer.write(annotated)

            if not args.no_display:
                cv2.imshow("Multimedia Expert System", annotated)
                wait = 0 if source.is_image else 1
                if cv2.waitKey(wait) & 0xFF == ord("q"):
                    break

            frame_idx += 1
            if args.max_frames and frame_idx >= args.max_frames:
                break

        source.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        logger.save()
        elapsed = time.time() - start
        fps = frame_idx / elapsed if elapsed else 0.0
        print("wrote", len(logger.rows), "events to", args.log)
        print("processed %d frames at %.1f FPS" % (frame_idx, fps))

    def _activities(self, wm):
        # pull the activity_* facts out of memory and make them readable
        acts = []
        for key in wm.facts:
            if not key[0].startswith(ACTIVITY_PREFIX):
                continue
            name = key[0][len(ACTIVITY_PREFIX) + 1:]
            if len(key) > 1:
                name += "(" + ", ".join(str(a) for a in key[1:]) + ")"
            acts.append(name)
        return sorted(acts)

    def stop(self):
        self.running = False


if __name__ == "__main__":
    App().run()
