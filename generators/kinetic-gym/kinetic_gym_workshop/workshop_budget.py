import math

import verifiers.v1 as vf
from pydantic import ConfigDict, Field, FiniteFloat


class SpendingState(vf.State):
    model_config = ConfigDict(strict=True, extra="forbid")

    limit_usd: FiniteFloat = Field(gt=0)
    spent_usd: FiniteFloat = Field(default=0.0, ge=0)
    traces: list[vf.Trace] = Field(default_factory=list, exclude=True)

    def track(self, trace):
        if not any(previous.id == trace.id for previous in self.traces):
            self.traces.append(trace)

    def summary(self):
        roles = []
        for trace in self.traces:
            cost, unknown, pending = 0.0, 0, 0
            for call in trace.calls:
                usage = call.usage
                if usage is not None and usage.cost is not None and math.isfinite(usage.cost) and usage.cost >= 0:
                    cost += usage.cost
                elif usage is None and call.error is not None:
                    continue  # rejected before billing, e.g. a 429 rate limit
                elif usage is not None or call.finish_reason or call.time.end:
                    unknown += 1
                else:
                    pending += 1
            roles.append(
                {
                    "role": trace.task.data.name,
                    "trace_id": trace.id,
                    "calls": len(trace.calls),
                    "provider_reported_usd": cost,
                    "unknown_cost_calls": unknown,
                    "pending_calls": pending,
                    "input_tokens": sum(call.usage.input_tokens for call in trace.calls if call.usage is not None),
                    "output_tokens": sum(
                        call.usage.completion_tokens for call in trace.calls if call.usage is not None
                    ),
                }
            )
        accounted = self.spent_usd + sum(role["provider_reported_usd"] for role in roles)
        # Reserve room for an in-flight response; this is not a provider billing cap.
        stop_at = self.limit_usd * 0.95
        reason = None
        if accounted >= stop_at:
            reason = "monetary_budget"
        elif any(role["unknown_cost_calls"] for role in roles):
            reason = "unknown_provider_cost"
        return {
            "requested_target_usd": self.limit_usd,
            "stop_at_model_boundary_usd": stop_at,
            "prior_provider_reported_usd": self.spent_usd,
            "accounted_usd": accounted,
            "stop_reason": reason,
            "roles": roles,
            "qualified": False,
            "limit_note": "Application-side boundary stop, not a provider billing cap; unknown completed-call costs stop further inference.",
        }
