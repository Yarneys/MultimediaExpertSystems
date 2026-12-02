import csv

'''
output side. ResultRenderer draws the object boxes, person boxes and the activity label onto the
frame. EventLogger collects one row per person per frame and dumps it to a csv at the end
(time, id, position, which rules fired), which is the event log the design asks for.
'''

OBJECT_COLOR = (0, 200, 0)
PERSON_COLOR = (255, 150, 0)
TEXT_COLOR = (0, 255, 50)


class ResultRenderer:
    def draw(self, frame, detections, people, results_by_person):
        import cv2       # only the renderer needs opencv, keep it out of the logger's import path
        for d in detections:
            x1, y1, x2, y2 = [int(v) for v in d.box]
            cv2.rectangle(frame, (x1, y1), (x2, y2), OBJECT_COLOR, 2)
            cv2.putText(frame, "%s %.2f" % (d.label, d.confidence), (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, OBJECT_COLOR, 1)

        for person in people:
            x1, y1, x2, y2 = [int(v) for v in person.box]
            cv2.rectangle(frame, (x1, y1), (x2, y2), PERSON_COLOR, 2)
            activities = results_by_person.get(person.id, {}).get("activities", [])
            label = "id %d: %s" % (person.id, ", ".join(activities) if activities else "...")
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 2)
        return frame


class EventLogger:
    FIELDS = ["time", "frame", "id", "x", "y", "activities", "rules_fired"]

    def __init__(self, path="events.csv"):
        self.path = path
        self.rows = []

    def log_event(self, frame_idx, t, person_id, position, activities, rules_fired):
        self.rows.append({
            "time": round(t, 3),
            "frame": frame_idx,
            "id": person_id,
            "x": round(position[0], 1),
            "y": round(position[1], 1),
            "activities": "|".join(activities),
            "rules_fired": "|".join(rules_fired),
        })

    def save(self):
        with open(self.path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)
