# decision/

The payment decision logic (`decide`). Written by Claude Code at the
owner's request (2026-12-18; the owner is new to Rust), explained to the
owner line by line before merging (plan, section 10: no code merges that the
owner cannot explain).

- Edits prompt for approval (`.claude/settings.json`); subagents never edit here.
- The contract is `crates/core/tests/decision.rs`. Do not change those tests
  to make an implementation pass.
