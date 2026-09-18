"""Knowledge-constrained generation and Pattern Q repair prompts."""
from __future__ import annotations

PATTERN_TEMPLATE_Q = """
Your SSR code does not follow the correct pattern. Please rewrite the SSR code to follow this pattern:

```python
sk0 = Sketch(plane={"normal": [0.0, 0.0, 1.0], "origin": [0.0, 0.0, 0.0], "x": [1.0, 0.0, 0.0]})
p0_0 = Profile()
p0_0.addLoop(Loop()
    .moveTo(x0,y0)
    .lineTo(x1,y1)
    .lineTo(x2,y2)
    .lineTo(x0,y0)
)
sk0.addProfile(p0_0)
shape0 = Extrude(sk0, distance=d0)

sk1 = Sketch(plane={"normal": [0.0, 0.0, 1.0], "origin": [0.0, 0.0, 0.0], "x": [1.0, 0.0, 0.0]})
p1_0 = Profile()
p1_0.addLoop(Loop()
    .moveTo(cx,cy)
    .circle(r)
)
sk1.addProfile(p1_0)
shape1 = Extrude(sk1, distance=d1)
shape0 = shape0.cut(shape1)
# End of code
```

""".strip()

def build_final_prompt(knowledge_constraints: str, augmented_input: str) -> str:
    return "\n".join(
        [
            knowledge_constraints.strip(),
            "",
            "# Your Task #",
            augmented_input.strip(),
            "",
        ]
    )

def format_retrieved_examples(examples: list[dict[str, object]]) -> str:
    blocks = []
    for rank, example in enumerate(examples, start=1):
        blocks.append(
            "\n".join(
                [
                    f"## Example {rank}",
                    "# Description",
                    str(example["description"]).strip(),
                    "# SSR Code",
                    str(example["code"]).strip(),
                ]
            )
        )
    return "\n\n".join(blocks)



def build_augmented_input(query: str, examples: list[dict[str, object]]) -> str:
    return "\n".join(
        [
            "# Target Description",
            query.strip(),
            "",
            "# Similar Text2SSR Examples",
            format_retrieved_examples(examples),
            "",
        ]
    )

