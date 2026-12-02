from knowledge import bind

'''
InferenceEngine does the forward chaining. run() keeps firing rules until nothing new shows up,
picking the highest priority rule that can still add a fact each pass (so stage 1 rules go before
stage 5 rules). if a rule is marked stop we quit early, thats how R2 ends the chain for a person.
'''


class InferenceEngine:
    def __init__(self, knowledge_base):
        self.kb = knowledge_base

    def match(self, working_memory):
        # first rule (by priority) that has a binding which would add a brand new fact
        for rule in self.kb.get_rules():
            for binding in rule.is_satisfied(working_memory):
                args = [bind(a, binding) for a in rule.conclusion.get("args", [])]
                key = tuple([rule.conclusion["fact"]] + args)
                if key not in working_memory.facts:
                    return rule, binding
        return None, None

    def run(self, working_memory, frame=0):
        fired = []
        while True:
            rule, binding = self.match(working_memory)
            if rule is None:
                break
            rule.fire(working_memory, binding, frame=frame)
            args = [bind(a, binding) for a in rule.conclusion.get("args", [])]
            fired.append((rule.id, args))
            if rule.stop:
                break
        return fired
