import json
from dataclasses import dataclass

'''
knowledge base side of the engine. Rule/KnowledgeBase hold the rules we load from rules.json,
WorkingMemory holds the facts for one person for the current frame. the actual forward chaining
lives in engine.py, this file just has the rule data and the pattern matching it leans on.

a fact is stored as a tuple (name, arg0, arg1, ...), e.g. ('holding_object', 'cell phone').
a rule condition can use a variable like '?x' so one rule covers every object label.
'''


def is_var(token):
    return isinstance(token, str) and token.startswith("?")


def bind(token, binding):
    # swap a variable for whatever its bound to, leave literals alone
    if is_var(token):
        return binding.get(token, token)
    return token


def match_positive(cond, wm, binding):
    # return every way this one condition can be satisfied, extending the binding we came in with
    name = cond["fact"]
    args = cond.get("args", [])
    restrict = cond.get("in")
    results = []
    for key in wm.query(name):
        keyArgs = list(key[1:])
        if len(keyArgs) != len(args):
            continue
        newBinding = dict(binding)
        ok = True
        for pattern, value in zip(args, keyArgs):
            if is_var(pattern):
                if pattern in newBinding and newBinding[pattern] != value:
                    ok = False
                    break
                newBinding[pattern] = value
            elif pattern != value:
                ok = False
                break
        if not ok:
            continue
        if restrict is not None:
            var = next((a for a in args if is_var(a)), None)
            if var is not None and newBinding.get(var) not in restrict:
                continue
        results.append(newBinding)
    return results


def match_conditions(conditions, wm):
    # returns the list of bindings that satisfy all the conditions, [] means the rule cant fire
    bindings = [{}]
    for cond in conditions:
        nextBindings = []
        if "absent_prefix" in cond:
            # true when nothing in memory starts with this prefix (used for "no activity fired yet")
            if not wm.has_prefix(cond["absent_prefix"]):
                nextBindings = bindings
        elif "not" in cond:
            inner = cond["not"]
            for b in bindings:
                groundArgs = [bind(a, b) for a in inner.get("args", [])]
                if not wm.query(inner["fact"], groundArgs):
                    nextBindings.append(b)
        else:
            for b in bindings:
                nextBindings.extend(match_positive(cond, wm, b))
        bindings = nextBindings
        if not bindings:
            break
    return bindings


@dataclass
class Rule:
    id: str
    conditions: list
    conclusion: dict
    priority: int = 50
    stop: bool = False

    def is_satisfied(self, working_memory):
        return match_conditions(self.conditions, working_memory)

    def fire(self, working_memory, binding, frame=0):
        name = self.conclusion["fact"]
        args = [bind(a, binding) for a in self.conclusion.get("args", [])]
        return working_memory.assert_fact(name, args, frame=frame, rule=self.id)


class KnowledgeBase:
    def __init__(self, path="rules.json"):
        self.path = path
        self.rules = []

    def load(self):
        with open(self.path) as f:
            data = json.load(f)
        self.rules = []
        for r in data["rules"]:
            self.rules.append(Rule(
                id=r["id"],
                conditions=r["if"],
                conclusion=r["then"],
                priority=r.get("priority", 50),
                stop=r.get("stop", False),
            ))
        self.validate()
        return self.rules

    def validate(self):
        seen = set()
        for r in self.rules:
            if r.id in seen:
                raise ValueError("duplicate rule id " + r.id)
            seen.add(r.id)
            if "fact" not in r.conclusion:
                raise ValueError("rule " + r.id + " is missing a conclusion fact")

    def get_rules(self):
        # lower priority number means it gets checked first (earlier stage)
        return sorted(self.rules, key=lambda r: r.priority)

    def add_rule(self, rule):
        self.rules.append(rule)


class WorkingMemory:
    def __init__(self):
        self.facts = {}     # key tuple -> little record of how it got here

    def assert_fact(self, name, args=(), confidence=1.0, frame=0, rule=None):
        key = tuple([name] + list(args))
        if key in self.facts:
            return False
        self.facts[key] = {
            "name": name,
            "args": list(args),
            "confidence": confidence,
            "frame": frame,
            "rule": rule,
        }
        return True

    def retract(self, name, args=()):
        self.facts.pop(tuple([name] + list(args)), None)

    def query(self, name, args=None):
        out = []
        for key in self.facts:
            if key[0] != name:
                continue
            if args is not None and list(key[1:]) != list(args):
                continue
            out.append(key)
        return out

    def has_prefix(self, prefix):
        return any(key[0].startswith(prefix) for key in self.facts)

    def clear_frame(self):
        self.facts = {}

    def all_facts(self):
        return list(self.facts.values())
