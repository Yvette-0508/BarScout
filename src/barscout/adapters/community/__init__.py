"""Community adapters: availability from endpoints platforms do not document.

Nothing lives here yet — Phase 1 lands the first one.

Ground rules for anything added to this package:

1.  **Read-only.** Observe availability. Never book, hold, modify, or cancel.
    Reservation sniping is the fastest way to turn a useful tool into a problem
    for the venues it depends on, and PRs adding it will be declined.
2.  **Off by default.** Registration is gated on
    ``BARSCOUT_ENABLE_COMMUNITY_ADAPTERS``, and enabling it prints a notice.
3.  **Polite by construction.** Honour the global rate limit, back off
    exponentially on 429/5xx, send an identifiable User-Agent, cache
    aggressively. A scraper that hammers an endpoint gets the whole project
    blocked.
4.  **Isolated.** One platform per module, behind the ``Adapter`` protocol, with
    contract tests against recorded fixtures. When a platform changes its
    payload — and it will — exactly one file should break.

Automated access to these endpoints generally violates the platform's Terms of
Service. That is why the choice is the operator's, made explicitly, and not a
default this project makes on their behalf.
"""
