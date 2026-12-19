"""Deterministic synthetic scenes shared by the build_qa golden test and the rule-answerer parity test."""

from __future__ import annotations

import random

from spvqa.data.relations import RelationParams, SceneObject, build_scene

P = RelationParams()
LABELS = ("cup", "bowl", "plate", "skis", "scissors", "dining table", "person")
COCO_LABELS = ("cup", "bowl", "knife", "skis", "scissors", "dining table", "person")


def obj(uid, label, box, depth=3.0, score=0.9):
    return SceneObject(uid, label, box, (box[2] - box[0]) * (box[3] - box[1]), depth, score)


def fixed_scenes():
    return [
        build_scene([obj(0, "cup", (200, 0, 300, 100)), obj(1, "bowl", (0, 0, 100, 100))], 640, 480, P),
        build_scene(
            [obj(0, "cup", (200, 0, 300, 100)), obj(1, "cup", (0, 0, 100, 100)), obj(2, "bowl", (0, 300, 100, 400))],
            640,
            480,
            P,
        ),
        build_scene(
            [
                obj(0, "cup", (200, 200, 300, 300)),
                obj(1, "bowl", (0, 200, 100, 300)),
                obj(2, "plate", (200, 0, 300, 100)),
            ],
            640,
            480,
            P,
        ),
        build_scene(
            [
                obj(0, "cup", (200, 0, 300, 100)),
                obj(1, "bowl", (0, 0, 100, 100)),
                obj(2, "fork", (0, 0, 10, 10), score=0.4),
            ],
            640,
            480,
            P,
        ),
        build_scene(
            [
                obj(0, "cup", (200, 0, 300, 100)),
                obj(1, "bowl", (0, 0, 100, 100)),
                obj(2, "cup", (0, 0, 10, 10), score=0.4),
            ],
            640,
            480,
            P,
        ),
        build_scene([obj(0, "cup", (0, 0, 50, 50))], 640, 480, P),
    ]


def random_scene(seed: int, labels=LABELS):
    """`labels` defaults to the set the golden file was made with; the parity tests pass COCO_LABELS (parseable)."""
    rng = random.Random(seed)
    objs = []
    for uid in range(rng.randint(1, 7)):
        x0, y0 = rng.uniform(0, 500), rng.uniform(0, 350)
        w, h = rng.uniform(20, 140), rng.uniform(20, 140)
        objs.append(
            obj(
                uid,
                rng.choice(labels),
                (x0, y0, x0 + w, y0 + h),
                depth=rng.uniform(0.5, 8.0),
                score=rng.choice((0.9, 0.9, 0.9, 0.4)),
            )
        )
    return build_scene(objs, 640, 480, P)
