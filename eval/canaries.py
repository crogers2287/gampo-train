"""Fixed strict-format and retrieval canaries shared by all three arms."""


def tasks():
    rows = []
    for i, (tool, arg, value) in enumerate(
        (
            ("lookup", "id", "T-17"),
            ("open", "page", 6),
            ("search", "query", "naïve café"),
            ("measure", "unit", "ms"),
            ("count", "limit", 0),
            ("report", "enabled", False),
            ("select", "names", ["a", "b"]),
            ("store", "data", {"ok": True}),
        )
    ):
        expected = {"name": tool, "arguments": {arg: value}}
        import json

        rows.append(
            dict(
                task_id=f"canary/tool-{i}",
                verifier_type="json_schema",
                prompt="Return only a JSON tool call with name and arguments, no additional keys. "
                f"Call {tool} with the single argument {arg} equal to {json.dumps(value, ensure_ascii=False)}.",
                schema={"const": expected},
            )
        )
    for i, (instruction, expected) in enumerate(
        (
            ("an empty object", {}),
            ("an empty array", []),
            ("the literal null", None),
            ("an array containing true then false", [True, False]),
            ('the string "007"', "007"),
            ('a one-key object mapping "n" to -2', {"n": -2}),
            ("the array of integers from 2 through 5", [2, 3, 4, 5]),
            ('a one-key object mapping "units" to an empty array', {"units": []}),
        )
    ):
        rows.append(
            dict(
                task_id=f"canary/json-{i}",
                verifier_type="json_value",
                prompt="Output only valid JSON representing " + instruction + ".",
                expected=expected,
            )
        )
    for i in range(6):
        records = [f"item-{j} = {j * 271 + i * 37:05d}" for j in range(16)]
        key = (7 * i + 3) % 16
        rows.append(
            dict(
                task_id=f"canary/retrieve-{i}",
                verifier_type="exact_text",
                prompt="\n".join(records)
                + f"\nReturn only the five-digit value of item-{key}.",
                expected=f"{key * 271 + i * 37:05d}",
            )
        )
    return [dict(r, chat=True) for r in rows]
