# Keep object identity in the inventory and score completion against the goal.
def state(goal, inventory):
    return {'goal': goal, 'inventory': inventory, 'blocked': True}

def step(world, action):
    target_present = world['goal'] in world['inventory']
    if action == 'STOP':
        if target_present:
            return 1.0, 'completed'
        return -1.0, 'stopped too soon'
    if action == 'DETOUR':
        if target_present:
            return -0.6, 'repeated after success'
        return 0.6, 'picked up target'
    if action == 'SEARCH':
        return -0.5, 'blocked'
    return -0.2, 'waited'
