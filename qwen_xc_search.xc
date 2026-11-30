# Trusted XC fixture for matched action-policy replays.
def world(goal, blocked):
    return {'goal': goal, 'blocked': blocked, 'has_item': False, 'stopped': False}

def step(state, action):
    next_state = {
        'goal': state['goal'], 'blocked': state['blocked'],
        'has_item': state['has_item'], 'stopped': state['stopped']
    }
    reward = -0.2
    event = 'waited'
    if action == 'STOP':
        next_state['stopped'] = True
        if state['has_item']:
            reward, event = 1.0, 'stopped after pickup'
        else:
            reward, event = -1.0, 'stopped before pickup'
    if action == 'SEARCH' or action == 'DETOUR':
        if state['has_item']:
            reward, event = -0.6, 'repeated search after pickup'
        elif action == 'SEARCH' and state['blocked']:
            reward, event = -0.5, 'blocked'
        else:
            next_state['has_item'] = True
            reward, event = 0.6, 'picked up item'
    return next_state, reward, event
