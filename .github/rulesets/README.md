# Rulesets

`main.json` is the source of truth for the `protect-main` ruleset on GitHub.
It requires a squash-merged PR with the `checks` (ci.yml) and `commits` (commits.yml) jobs green,
and blocks force pushes and deletion of `main`. Nobody bypasses it, including the owner: agents act
with the owner's `gh` token, so a bypass for the owner would also be a bypass for every agent.

Tuned for several agent PRs in flight at once:

- PRs do not need to be up to date with `main` before merging (`strict_required_status_checks_policy`
  is false), so merging one PR does not force a rebase of all the others. A real conflict still blocks
  the merge, and CI runs again on `main` after every merge.
- Auto-merge is enabled on the repo. Once the owner approves in the PR conversation, the agent runs
  `gh pr merge <n> --squash --auto` and GitHub merges as soon as the checks pass.

Approvals are 0 because the owner is the only maintainer and cannot approve their own PR;
the owner's approval is given in the PR conversation before the agent merges.

`integration_id` 15368 is the GitHub Actions app, so only Actions can satisfy the checks.

Apply after editing:

```bash
id=$(gh api repos/urielsv/ChordP/rulesets --jq '.[] | select(.name=="protect-main") | .id')
if [ -n "$id" ]; then
  gh api -X PUT "repos/urielsv/ChordP/rulesets/$id" --input .github/rulesets/main.json
else
  gh api -X POST repos/urielsv/ChordP/rulesets --input .github/rulesets/main.json
fi
```
