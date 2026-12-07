"""Connect mini-SWE-agent's DefaultAgent to the frozen Basalt model and test environment."""

import time

from minisweagent import __version__
from minisweagent.agents.default import DefaultAgent
from minisweagent.exceptions import InterruptAgentFlow, Submitted, TimeExceeded
from minisweagent.models.utils.actions_text import (
    format_observation_messages,
    parse_regex_actions,
)


class AnswerSheet:
    """AIME submissions carry text. This environment cannot execute programs."""

    def get_template_vars(self):
        return {}

    def serialize(self):
        return {"info": {"config": {"environment_type": "answer-sheet"}}}

    def execute(self, action):
        text = action["answer"]
        raise Submitted(
            dict(
                role="exit",
                content=text,
                extra=dict(exit_status="Submitted", submission=text),
            )
        )


def time_exceeded():
    return TimeExceeded(dict(role="exit", content="Problem time limit reached",
                             extra=dict(exit_status="TimeExceeded", submission="")))


def remaining_time(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise time_exceeded()
    return remaining


class TimedEnvironment:
    def __init__(self, env, deadline):
        self.env = env
        self.deadline = deadline

    def serialize(self):
        return self.env.serialize()

    def get_template_vars(self):
        return self.env.get_template_vars()

    def execute(self, action):
        remaining = remaining_time(self.deadline)
        try:
            if isinstance(self.env, AnswerSheet):
                return self.env.execute(action)
            return self.env.execute(action, timeout=min(remaining, self.env.config.timeout))
        finally:
            # Docker can return a timeout as a normal observation. A late
            # submission also has to stop here before the agent accepts it.
            remaining_time(self.deadline)


class BasaltModel:
    def __init__(self, ask, deadline, math):
        self.ask = ask
        self.deadline = deadline
        self.math = math
        self.tokens = 0
        self.windows = 0
        self.usage = dict(
            first_input=0, input_processed=0, thinking=0, regular=0, control=0
        )

    def get_template_vars(self):
        return {}

    def serialize(self):
        return {
            "info": {"config": {"model_type": "Basalt"}, "emitted_tokens": self.tokens}
        }

    def format_message(self, **fields):
        return fields

    def format_observation_messages(self, message, outputs, template_vars=None):
        return format_observation_messages(
            outputs,
            observation_template="Exit {{output.returncode}}\n{{output.output[:5000]}}",
            template_vars=template_vars,
        )

    def query(self, messages):
        dialog = [{k: m[k] for k in ("role", "content")} for m in messages]
        remaining_time(self.deadline)
        response = self.ask(dialog, self.tokens, self.deadline)
        while "overflow" in response and len(dialog) > 3:
            # Preserve the task and latest observation when a long shell listing fills context.
            del dialog[2]
            remaining_time(self.deadline)
            response = self.ask(dialog, self.tokens, self.deadline)
        if "overflow" in response:
            raise ValueError(
                "initial task or latest observation exceeds the fixed context"
            )
        stats = response["usage"]
        if not self.usage["first_input"]:
            self.usage["first_input"] = stats["first_input"]
        for key in ("input_processed", "thinking", "regular", "control"):
            self.usage[key] += stats[key]
        self.tokens += response["tokens"]
        self.windows += response["windows"]
        if response.get("reload_needed"):
            # A killed GPU worker cannot report its final prompt-read counter.
            self.usage["input_processed_complete"] = False
        if response["stop_reason"] == "repetition":
            raise InterruptAgentFlow(dict(
                role="exit", content="Stopped a repeated passage",
                extra=dict(exit_status="RepeatedOutput", submission="", repetition=response["repetition"]),
            ))
        if response["stop_reason"] == "timeout":
            raise time_exceeded()
        remaining_time(self.deadline)
        if response["stop_reason"] != "eos":
            raise ValueError("incomplete model response")
        text = response["text"]
        actions = (
            [dict(answer=text)]
            if self.math
            else parse_regex_actions(
                text,
                action_regex=r"```(?:mswea_bash_command|bash|sh)\s*\n(.*?)\n```",
                format_error_template="Send exactly one fenced bash command. Found {{actions|length}}.",
            )
        )
        return dict(
            role="assistant",
            content=text,
            extra=dict(actions=actions, tokens=response["tokens"]),
        )


def run_agent(task, ask, rules, env, trace, *, deadline=None):
    if __version__ != rules["harness_version"]:
        raise ValueError("mini-SWE-agent version differs from the registered harness")
    math = isinstance(env, AnswerSheet)
    limit = rules["problem_time_limit_seconds"]
    if deadline is None:
        deadline = time.monotonic() + limit
    model = BasaltModel(ask, deadline, math)
    system = (
        "Solve this math problem without tools. Show your work if useful. End with Final: NNN."
        if math
        else "You operate a Linux shell in /app. Send exactly one fenced bash block per turn. "
        "Files persist across turns. When the deliverable is saved, run "
        "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT in a fenced bash block."
    )
    agent = DefaultAgent(
        model,
        TimedEnvironment(env, deadline),
        system_template=system,
        instance_template="{{task}}",
        step_limit=1 if math else rules["terminal_max_turns"],
        cost_limit=0,
        wall_time_limit_seconds=limit,
        output_path=trace,
    )
    outcome = agent.run(task)
    return dict(
        text=outcome["submission"],
        tokens=model.tokens,
        turns=agent.n_calls,
        exit_status=outcome["exit_status"],
        harness_version=__version__,
        hit_cap=False,
        windows=model.windows,
        usage=model.usage,
        **({"repetition": outcome["repetition"]} if "repetition" in outcome else {}),
    )
