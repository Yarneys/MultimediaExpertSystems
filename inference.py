import networkx as nx

'''
conclude basefacts in base facts file, then use forward chaining on it to perform conclusions


Then use those with this forward chaining to perform an inference

'''

# create a directed graph
G = nx.DiGraph()

# add edges from a list of tuples
G.add_edges_from([('humanConf > 0.5', 'person present'),\

                  ('phone conf > 0.5', 'phone detected'),\
                  ('person present', 'hand holding phone'),\
                  ('phone detected', 'hand holding phone'),\
                  ('phone midpoint near wrist', 'hand holding phone'),\

                  ('book conf > 0.5', 'book detected'),\
                  ('person present', 'hand holding book'),\
                  ('book detected', 'hand holding book'),\
                  ('book midpoint near wrist', 'hand holding book'),\
                  
                  ('cup/bottle conf > 0.5', 'cup/bottle detected'),\
                  ('person present', 'hand holding cup/bottle'),\
                  ('cup/bottle detected', 'hand holding cup/bottle'),\
                  ('cup/bottle midpoint near wrist', 'hand holding cup/bottle'),\
                  
                  ('hand holding phone', 'person using phone'),\
                  ('phone not near ear', 'person using phone'),\
                  
                  ('hand holding phone', 'person talking on phone'),\
                  ('phone near ear', 'person talking on phone'),\
                  
                  ('hand holding cup/bottle', 'person drinking'),\
                  ('cup/bottle near mouth', 'person drinking'),\
                  
                  ('person present', 'person stationary'),\
                  ('abdomen above keypoints stationary', 'person stationary'),\

                  ('tv conf > 0.5', 'tv detected'),\
                  ('tv detected', 'person watching tv'),\
                  ('person stationary', 'person watching tv'),\
                  
                  ('person stationary', 'person reading'),\
                  ('hand holding book', 'person reading'),\
                  
                  ('person present', 'person walking'),\
                  ('abdomen above keypoints nonstationary', 'person walking'),\
                  
                  ('person reading', 'person multitasking'),\
                  ('person watching tv', 'person multitasking'),\
                  ('person drinking', 'person multitasking'),\
                  ('person talking on phone', 'person multitasking'),\
                  ('person using phone', 'person multitasking'),\
                  ('person walking', 'person multitasking')])

# only needs at least 2 for multitasking to be true
G.nodes['person multitasking']['min_count'] = 2


ACTIVITIES = {
    'person using phone', 'person talking on phone', 'person drinking',
    'person reading', 'person watching tv', 'person walking',
    'person stationary', 'person multitasking',
}

def forward_chain(base_facts):
    known = set(base_facts)
    firedRules = []

    changed = True
    while changed:                   
        changed = False
        for node in G.nodes:
            if node in known:
                continue
            conditions = list(G.predecessors(node))
            if not conditions:          
                continue

            true_count = sum(1 for c in conditions if c in known)
            needed = G.nodes[node].get('min_count', len(conditions))

            if true_count >= needed:
                known.add(node)
                firedRules.append(node)
                changed = True


    activities = [f for f in firedRules if f in ACTIVITIES]
    if 'person present' in known and activities: # person present and facts
        conclusion = ", ".join(activities)
    elif 'person present' in known: # person present no facts
        conclusion = "activity unknown"
    else: # no person no facts 
        conclusion = "no person"

    return conclusion, firedRules

