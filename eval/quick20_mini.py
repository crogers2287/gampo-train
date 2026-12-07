"""Connect mini-SWE-agent's DefaultAgent to the frozen Basalt model and test environment."""

from minisweagent import __version__
from minisweagent.agents.default import DefaultAgent
from minisweagent.exceptions import LimitsExceeded, Submitted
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


class BasaltModel:
    def __init__(self, ask, rules, math):
        self.ask = ask
        self.math = math
        self.budget = rules[
            "aime_max_output_tokens" if math else "terminal_max_output_tokens"
        ]
        self.per_turn = self.budget if math else rules["terminal_max_tokens_per_turn"]
        self.tokens = 0
        self.hit_cap = False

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
        limit = min(self.per_turn, self.budget - self.tokens)
        if limit <= 0:
            raise LimitsExceeded(
                dict(
                    role="exit",
                    content="Token budget exhausted",
                    extra=dict(exit_status="TokenLimit", submission=""),
                )
            )
        dialog = [{k: m[k] for k in ("role", "content")} for m in messages]
        response = self.ask(dialog, limit)
        while "overflow" in response and len(dialog) > 3:
            # Preserve the task and latest observation when a long shell listing fills context.
            del dialog[2]
            response = self.ask(dialog, limit)
        if "overflow" in response:
            raise ValueError(
                "initial task or latest observation exceeds the fixed context"
            )
        self.tokens += response["tokens"]
        self.hit_cap |= response["hit_cap"]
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


def run_agent(task, ask, rules, env, trace):
    if __version__ != rules["harness_version"]:
        raise ValueError("mini-SWE-agent version differs from the registered harness")
    math = isinstance(env, AnswerSheet)
    model = BasaltModel(ask, rules, math)
    system = (
        "Solve this math problem without tools. Show your work if useful. End with Final: NNN."
        if math
        else "You operate a Linux shell in /app. Send exactly one fenced bash block per turn. "
        "Files persist across turns. When the deliverable is saved, run "
        "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT in a fenced bash block."
    )
    agent = DefaultAgent(
        model,
        env,
        system_template=system,
        instance_template="{{task}}",
        step_limit=1 if math else rules["terminal_max_turns"],
        cost_limit=0,
        wall_time_limit_seconds=rules["terminal_time_limit_seconds"],
        output_path=trace,
    )
    outcome = agent.run(task)
    return dict(
        text=outcome["submission"],
        tokens=model.tokens,
        turns=agent.n_calls,
        exit_status=outcome["exit_status"],
        harness_version=__version__,
        hit_cap=model.hit_cap
        or outcome["exit_status"] in ("LimitsExceeded", "TokenLimit", "TimeExceeded"),
    )
