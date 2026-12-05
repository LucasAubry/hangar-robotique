"""Small neural grasp policy trained online on local depth observations."""
from itertools import product
import re
import unicodedata

import numpy as np


# Height and jaw closure offsets around the geometrically feasible grasp.
ACTIONS = np.asarray(list(product((-1, 0, 1), repeat=2)))
INPUTS, HIDDEN = 6, 32
OUTPUTS = len(ACTIONS) + 2


def enabled(lesson):
    steps = (lesson or {}).get('steps', ())
    return len(steps) == 1 and steps[0]['op'] == 'pick_unknown'


def correction(text):
    """Two independent teaching targets; zero means no instruction on this axis."""
    text = ''.join(c for c in unicodedata.normalize('NFD', text.lower()) if not unicodedata.combining(c))
    phrases = {'plus bas': (0,-1), 'plus haut': (0,1), 'serre moins': (1,-1),
               'moins fort': (1,-1), 'serre plus': (1,1), 'plus fort': (1,1)}
    labels = [0, 0]
    for part in re.split(r'\s+et\s+|[,;]', text.strip(' .!')):
        if not part.strip():
            continue
        matched = {(axis, sign) for phrase, (axis, sign) in phrases.items()
                   if re.fullmatch(r'(?:(?:prends|attrape|saisis|serre)(?:[- ](?:le|la))?\s+)?(?:un peu\s+)?'+phrase+r'(?:\s+fort)?', part.strip())}
        if len(matched) != 1:
            raise ValueError('Correction de prise attendue : « plus bas », « plus haut », « serre moins » ou « serre plus ».')
        axis, sign = matched.pop()
        if labels[axis] == -sign:
            raise ValueError('Deux corrections opposées portent sur le même mouvement.')
        labels[axis] = sign
    return labels


def blank():
    rng = np.random.default_rng(815)
    return dict(version=1, count=0, examples=[],
                w=rng.normal(0, .45, (INPUTS,HIDDEN)).tolist(), b=[0.]*HIDDEN,
                v=np.zeros((HIDDEN,OUTPUTS)).tolist(), c=[0.]*OUTPUTS)


def snapshot(model):
    return {key:model[key] for key in ('version','count','w','b','v','c')}


def parameters(model):
    weights = [np.asarray(model[key], dtype=float) for key in ('w','b','v','c')]
    for array, shape in zip(weights, ((INPUTS,HIDDEN),(HIDDEN,),(HIDDEN,OUTPUTS),(OUTPUTS,))):
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError('Poids du réseau de prise invalides.')
    return weights


def features(width, height, center, roll, rig):
    x,y = rig.xy(center)
    return np.clip([width/.04-1, height/.04-1, (x-.22)/.12, y/.16,
                    np.sin(2*roll), np.cos(2*roll)], -2, 2).tolist()


def choose(model, observation, labels, training, on_decision=None):
    w,b,v,c = parameters(model)
    hidden = np.tanh(np.asarray(observation) @ w + b)
    raw = hidden @ v + c
    success = 1/(1+np.exp(-np.clip(raw[:len(ACTIONS)], -40, 40)))
    target = np.tanh(raw[-2:])
    scores = success - .38*np.sum((ACTIONS-target)**2, axis=1)
    allowed = np.flatnonzero(np.all((np.asarray(labels)==0) | (ACTIONS==labels), axis=1))
    if training and model['count'] % 3 == 1:
        # Explore each admissible action over successive training cycles.
        action = int(allowed[(model['count']//3) % len(allowed)])
    else:
        action = int(allowed[np.argmax(scores[allowed])])
    if on_decision is not None:
        on_decision(dict(layers=(tuple(observation), tuple(hidden), tuple(np.r_[success,target])),
                         action=action))
    return action


def learn(model, example):
    x = np.asarray(example['observation'], dtype=float)
    action, ok, labels = (example[k] for k in ('action','ok','labels'))
    if (x.shape != (INPUTS,) or not np.isfinite(x).all() or np.max(np.abs(x))>2
            or type(action) is not int or not 0<=action<len(ACTIONS) or type(ok) is not bool
            or len(labels)!=2 or any(value not in (-1,0,1) for value in labels)):
        raise ValueError('Exemple neuronal de prise invalide.')
    examples = (model['examples']+[example])[-128:]
    # Replay old attempts plus the current one. Give a new correction influence
    # immediately, even when the previous buffer contains a contrary preference.
    batch = examples + [example]*min(12, len(examples))
    inputs = np.asarray([e['observation'] for e in batch])
    actions = [e['action'] for e in batch]
    outcomes = np.asarray([e['ok'] for e in batch], dtype=float)
    targets = np.asarray([e['labels'] for e in batch])
    rows = np.arange(len(batch))
    w,b,v,c = parameters(model)
    for _ in range(12):
        hidden = np.tanh(inputs @ w + b)
        raw = hidden @ v + c
        gradient = np.zeros_like(raw)
        probabilities = 1/(1+np.exp(-np.clip(raw[rows, actions], -40, 40)))
        gradient[rows, actions] = probabilities-outcomes
        preferences = np.tanh(raw[:, -2:])
        gradient[:, -2:] = (preferences-targets)*(1-preferences**2)*(targets!=0)
        gradient /= len(batch)
        back = (gradient @ v.T)*(1-hidden**2)
        v -= .11*hidden.T @ gradient
        c -= .11*gradient.sum(axis=0)
        w -= .11*inputs.T @ back
        b -= .11*back.sum(axis=0)
    return dict(version=1,count=model['count']+1,examples=examples,
                w=w.tolist(),b=b.tolist(),v=v.tolist(),c=c.tolist())
